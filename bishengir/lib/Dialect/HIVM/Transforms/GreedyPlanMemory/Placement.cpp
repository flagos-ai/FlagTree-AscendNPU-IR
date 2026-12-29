//===- Placement.cpp - Order and place slots ------------------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "Placement.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <numeric>
#include <optional>

namespace mlir::hivm::greedy {

char NoFitFound::ID;

void NoFitFound::log(llvm::raw_ostream &os) const {
  os << "NoFitFound: entry " << index << " needs " << sizeBytes
     << " bytes, capacity " << capacityBytes
     << " bytes, unshared_live_bytes=" << unsharedLiveBytes;
}

namespace {

/// An assigned slot and its byte offset, kept in ascending address order.
struct PlacedSlot {
  SlotIndex index;
  uint64_t offset;
};

/// Compare sorted closed intervals. A shared endpoint counts as overlap.
bool overlaps(const StorageSlot &a, const StorageSlot &b) {
  auto i = a.lifetimes.begin(), j = b.lifetimes.begin();
  while (i != a.lifetimes.end() && j != b.lifetimes.end()) {
    if (i->end < j->begin)
      ++i;
    else if (j->end < i->begin)
      ++j;
    else
      return true;
  }
  return false;
}

/// Count time conflicts independent of permissions or physical offsets.
llvm::SmallVector<size_t> computeDegrees(llvm::ArrayRef<StorageSlot> slots) {
  llvm::SmallVector<size_t> degree(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    if (!slots[i].sizeBytes)
      continue;
    for (size_t j = 0; j < i; ++j)
      if (slots[j].sizeBytes && overlaps(slots[i], slots[j])) {
        ++degree[i];
        ++degree[j];
      }
  }
  return degree;
}

/// If the sort keys are equal, place the slot with the lower index first.
llvm::SmallVector<SlotIndex>
computePlacementOrder(const PlacementInput &placementInput, SlotOrder policy) {
  const auto &slots = placementInput.slots;
  llvm::SmallVector<SlotIndex> order(slots.size());
  std::iota(order.begin(), order.end(), SlotIndex{0});

  auto bySize = [&](size_t i, size_t j) {
    const auto &a = slots[i], &b = slots[j];
    if (a.sizeBytes != b.sizeBytes)
      return a.sizeBytes > b.sizeBytes;
    auto beginA = a.lifetimes.front().begin;
    auto beginB = b.lifetimes.front().begin;
    return beginA != beginB ? beginA < beginB : i < j;
  };
  auto span = [&](size_t i) {
    const auto &ranges = slots[i].lifetimes;
    return ranges.back().end - ranges.front().begin;
  };
  switch (policy) {
  case SlotOrder::Input:
    break;
  case SlotOrder::Size:
    llvm::sort(order, bySize);
    break;
  case SlotOrder::Lifetime:
    llvm::sort(order, [&](size_t i, size_t j) {
      return span(i) != span(j) ? span(i) > span(j) : bySize(i, j);
    });
    break;
  case SlotOrder::Degree:
  case SlotOrder::SizeAndDegree: {
    auto degrees = computeDegrees(slots);
    auto threshold =
        llvm::divideCeil(placementInput.capacityBytes, uint64_t(3));
    llvm::sort(order, [&](size_t i, size_t j) {
      // SizeAndDegree uses degree only for ties up to one third of capacity.
      bool compareDegree = policy == SlotOrder::Degree ||
                           (slots[i].sizeBytes == slots[j].sizeBytes &&
                            slots[i].sizeBytes <= threshold);
      if (compareDegree && degrees[i] != degrees[j])
        return degrees[i] > degrees[j];
      return bySize(i, j);
    });
    break;
  }
  }
  return order;
}

/// Scan the slots in address order. Skip slots that can share storage
/// with the requested slot.
///
/// Align the start of each gap before measuring the available space.
/// First Fit uses the first gap that fits. Best Fit uses the smallest
/// gap that fits. For a 64-byte slot, it prefers 80 usable bytes over 128.
/// If two gaps have the same usable size, choose the lower address.
///
/// Try the space after the last conflicting slot only if no gap fits.
/// This space may start below the current peak if later slots can share
/// storage with the requested slot.
std::optional<uint64_t> findGapOffset(const PlacementInput &placementInput,
                                      SlotIndex index,
                                      llvm::ArrayRef<PlacedSlot> placed,
                                      FitPolicy policy) {
  const StorageSlot &request = placementInput.slots[index];
  uint64_t cursor = 0;
  auto alignCursor = [&]() -> std::optional<uint64_t> {
    uint64_t padding =
        (request.alignmentBytes - cursor % request.alignmentBytes) %
        request.alignmentBytes;
    if (padding > placementInput.capacityBytes - cursor)
      return std::nullopt;
    return cursor + padding;
  };

  std::optional<uint64_t> bestOffset;
  uint64_t bestGapBytes = UINT64_MAX;
  for (auto [i, offset] : placed) {
    const auto &other = placementInput.slots[i];
    if (!request.memoryUnique && !other.memoryUnique &&
        !overlaps(request, other))
      continue;

    auto alignedStart = alignCursor();
    if (!alignedStart)
      break;
    if (*alignedStart <= offset &&
        request.sizeBytes <= offset - *alignedStart) {
      uint64_t gapBytes = offset - *alignedStart;
      if (policy == FitPolicy::FirstFit || gapBytes == request.sizeBytes)
        return alignedStart;
      if (gapBytes < bestGapBytes) {
        bestGapBytes = gapBytes;
        bestOffset = alignedStart;
      }
    }

    // Disjoint lifetimes may already share part of this address range.
    cursor = std::max(cursor, offset + other.sizeBytes);
  }

  // TODO: Compare this peak-aware policy with standard Best Fit, which
  // also considers the tail. Measure how often each policy fits all slots
  // within capacity and how much peak memory each uses.
  if (bestOffset)
    return bestOffset;

  auto tail = alignCursor();
  if (tail && request.sizeBytes <= placementInput.capacityBytes - *tail)
    return tail;
  return std::nullopt;
}

// Check every overlap. An in-place candidate allows reuse only at its event.
bool blocksInplaceReuse(const PlacementInput &placementInput, SlotIndex index,
                        uint64_t base, PlacedSlot placement,
                        llvm::ArrayRef<InplaceCandidate> inplaceCandidates) {
  const auto &requestedSlot = placementInput.slots[index];
  const auto &placedSlot = placementInput.slots[placement.index];
  if (base >= placement.offset + placedSlot.sizeBytes ||
      placement.offset >= base + requestedSlot.sizeBytes)
    return false;
  if (requestedSlot.memoryUnique || placedSlot.memoryUnique)
    return true;
  for (auto requestedLife : requestedSlot.lifetimes)
    for (auto placedLife : placedSlot.lifetimes) {
      if (requestedLife.end < placedLife.begin ||
          placedLife.end < requestedLife.begin)
        continue;
      if (base != placement.offset ||
          !llvm::any_of(inplaceCandidates, [&](InplaceCandidate candidate) {
            if (candidate.inputSlot == index &&
                candidate.outputSlot == placement.index)
              return requestedLife.end == candidate.eventIndex &&
                     candidate.eventIndex == placedLife.begin;
            return candidate.outputSlot == index &&
                   candidate.inputSlot == placement.index &&
                   placedLife.end == candidate.eventIndex &&
                   candidate.eventIndex == requestedLife.begin;
          }))
        return true;
    }
  return false;
}

/// Try the offsets of slots already placed for an in-place operation.
/// The input or the output may be placed first. Both must start at the
/// same address. Return the lowest offset that passes all overlap checks.
std::optional<uint64_t>
findInplaceOffset(const PlacementInput &placementInput, SlotIndex index,
                  llvm::ArrayRef<PlacedSlot> placed,
                  const PlacementResult &plan,
                  llvm::ArrayRef<InplaceCandidate> inplaceCandidates,
                  llvm::ArrayRef<uint8_t> assigned) {
  const StorageSlot &slot = placementInput.slots[index];
  std::optional<uint64_t> lowest;
  for (auto candidate : inplaceCandidates) {
    SlotIndex otherIndex = candidate.inputSlot == index ? candidate.outputSlot
                                                        : candidate.inputSlot;
    if (!assigned[otherIndex])
      continue;

    uint64_t base = plan.offsetsBytes[otherIndex];
    if (base % slot.alignmentBytes ||
        slot.sizeBytes > placementInput.capacityBytes - base)
      continue;

    bool blocked = llvm::any_of(placed, [&](PlacedSlot placement) {
      return blocksInplaceReuse(placementInput, index, base, placement,
                                inplaceCandidates);
    });
    if (!blocked && (!lowest || base < *lowest))
      lowest = base;
  }
  return lowest;
}

/// Keep placed slots in address order and results in the original slot order.
/// Track assigned slots separately because offset zero is valid.
struct PlacementState {
  explicit PlacementState(size_t count) : assigned(count, 0) {
    result.offsetsBytes.resize(count);
    placed.reserve(count);
  }

  void assign(SlotIndex index, uint64_t offset, uint64_t sizeBytes) {
    auto pos = llvm::lower_bound(placed, offset,
                                 [](PlacedSlot placement, uint64_t addr) {
                                   return placement.offset < addr;
                                 });
    placed.insert(pos, {index, offset});
    result.offsetsBytes[index] = offset;
    assigned[index] = 1;
    result.peakBytes = std::max(result.peakBytes, offset + sizeBytes);
  }

  llvm::SmallVector<PlacedSlot> placed;
  llvm::SmallVector<uint8_t> assigned;
  PlacementResult result;
};

/// Compare a normal gap with the lowest legal same-base candidate.
std::optional<uint64_t>
selectSlotOffset(const PlacementInput &placementInput, SlotIndex index,
                 const PlacementState &state, FitPolicy policy,
                 llvm::ArrayRef<InplaceCandidate> inplaceCandidates) {
  auto inplace =
      findInplaceOffset(placementInput, index, state.placed, state.result,
                        inplaceCandidates, state.assigned);
  // Best Fit prefers in-place reuse if it keeps the current peak.
  // We can skip the gap search because no gap can lower that peak.
  if (policy == FitPolicy::BestFit && inplace &&
      *inplace + placementInput.slots[index].sizeBytes <=
          state.result.peakBytes)
    return inplace;

  auto gap = findGapOffset(placementInput, index, state.placed, policy);
  if (!inplace)
    return gap;
  if (!gap)
    return inplace;

  // First Fit wants the lower address. For Best Fit, sharing would grow the
  // peak here, so a lower address also gives a lower peak.
  return std::min(*gap, *inplace);
}

// This diagnostic counts both slots of an in-place candidate. It cannot
// prove that the request is infeasible.
uint64_t unsharedLiveBytes(const PlacementInput &placementInput) {
  uint64_t peak = 0;
  for (const auto &entry : placementInput.slots) {
    for (auto start : entry.lifetimes) {
      uint64_t live = 0;
      for (const auto &other : placementInput.slots)
        if (other.memoryUnique || llvm::any_of(other.lifetimes, [&](auto life) {
              return life.begin <= start.begin && start.begin <= life.end;
            }))
          live = llvm::SaturatingAdd(live, other.sizeBytes);
      peak = std::max(peak, live);
    }
  }
  return peak;
}

} // namespace

llvm::Expected<PlacementResult>
GreedyStoragePlanner::plan(const PlacementInput &placementInput,
                           GreedyOptions options) const {
  for (auto [i, slot] : llvm::enumerate(placementInput.slots)) {
    if (!slot.alignmentBytes || slot.lifetimes.empty())
      return llvm::createStringError("invalid request %zu", i);
    int64_t previousEnd = -1;
    for (auto life : slot.lifetimes) {
      if (life.begin <= previousEnd || life.end < life.begin)
        return llvm::createStringError("invalid lifetime %zu", i);
      previousEnd = life.end;
    }
  }

  llvm::SmallVector<llvm::SmallVector<InplaceCandidate, 2>> candidatesBySlot(
      placementInput.slots.size());
  for (auto candidate : placementInput.inplaceCandidates) {
    if (candidate.inputSlot >= candidatesBySlot.size() ||
        candidate.outputSlot >= candidatesBySlot.size() ||
        candidate.inputSlot == candidate.outputSlot || candidate.eventIndex < 0)
      return llvm::createStringError("invalid handoff");
    if (!llvm::any_of(
            placementInput.slots[candidate.inputSlot].lifetimes,
            [&](auto life) { return life.end == candidate.eventIndex; }) ||
        !llvm::any_of(
            placementInput.slots[candidate.outputSlot].lifetimes,
            [&](auto life) { return life.begin == candidate.eventIndex; }))
      return llvm::createStringError("invalid handoff event");
    candidatesBySlot[candidate.inputSlot].push_back(candidate);
    candidatesBySlot[candidate.outputSlot].push_back(candidate);
  }

  PlacementState state(candidatesBySlot.size());
  for (size_t i : computePlacementOrder(placementInput, options.order)) {
    // Empty vcast temporaries still need a pointer, but never occupy a hole.
    if (!placementInput.slots[i].sizeBytes)
      continue;

    auto offset = selectSlotOffset(placementInput, i, state, options.fit,
                                   candidatesBySlot[i]);
    if (!offset)
      return llvm::make_error<NoFitFound>(i, placementInput.slots[i].sizeBytes,
                                          placementInput.capacityBytes,
                                          unsharedLiveBytes(placementInput));

    state.assign(i, *offset, placementInput.slots[i].sizeBytes);
  }
  return std::move(state.result);
}

} // namespace mlir::hivm::greedy
