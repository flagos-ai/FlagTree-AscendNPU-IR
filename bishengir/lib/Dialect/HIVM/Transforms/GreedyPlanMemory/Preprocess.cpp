//===- Preprocess.cpp - Prepare local storage groups ----------------------===//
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

#include "GreedyPlanMemory.h"
#include "Inplace.h"
#include "LocalMemoryUtils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::hivm::greedy {
namespace {

/// A bound slot is occupied by the union of its members' closed intervals.
/// Adjacent intervals have no free event between them. Keep genuine gaps
/// available for other slots, regardless of the order bindings were found.
void mergeLifetimes(llvm::SmallVectorImpl<LiveInterval> &intervals) {
  if (intervals.size() < 2)
    return;
  llvm::sort(intervals, [](LiveInterval lhs, LiveInterval rhs) {
    return lhs.begin < rhs.begin;
  });
  size_t last = 0;
  for (auto next : llvm::drop_begin(intervals)) {
    auto &current = intervals[last];
    // Event indices are nonnegative. Subtract to avoid overflowing end + 1.
    if (next.begin - current.end > 1)
      intervals[++last] = next;
    else
      current.end = std::max(current.end, next.end);
  }
  intervals.resize(last + 1);
}

// Keep the line-oriented trace stable for the offline layout comparisons.
void printStageTrace(llvm::raw_ostream &os,
                     const BufferLivenessAnalysis &bufferLiveness,
                     const PlacementRequest &request) {
  llvm::DenseMap<mlir::Value, unsigned> rootIds;
  (void)bufferLiveness.forEachBufferInAllocOrder([&](mlir::Value root) {
    rootIds.try_emplace(root, rootIds.size());
    return mlir::success();
  });
  (void)bufferLiveness.forEachBufferInAllocOrder([&](mlir::Value root) {
    const auto &life = request.bufferLifetimes.at(root);
    // UB12 calls the first possible write "gen", even when a loop has
    // reserved the buffer earlier. Keep this spelling for archived traces.
    const auto *firstWrite = bufferLiveness.getFirstWrite(root);
    os << "UB12 life " << rootIds.at(root) << ' ' << life.begin << ' '
       << life.end << " gen " << (firstWrite ? firstWrite->index : -1)
       << " slots ";
    llvm::interleave(request.slotIndicesByBuffer.at(root), os, " ");
    os << '\n';
    return mlir::success();
  });

  (void)bufferLiveness.forEachEvent([&](const LivenessEvent &event) {
    for (mlir::OpOperand &operand : event.operation->getOpOperands()) {
      llvm::ArrayRef<mlir::Value> roots =
          bufferLiveness.getAliasAnalysis().getAllocations(operand.get());
      if (roots.empty())
        continue;

      os << "UB12 sources " << event.index << ' ' << operand.getOperandNumber()
         << ' ';
      llvm::interleave(
          roots, os, [&](mlir::Value root) { os << rootIds.at(root); }, " ");
      os << '\n';
    }
    return mlir::success();
  });

  for (auto [id, slot] : llvm::enumerate(request.placementInput.slots))
    os << "UB15 slot " << id << ' ' << slot.sizeBytes << ' '
       << slot.alignmentBytes << ' ' << slot.memoryUnique << '\n';

  for (const InplaceCandidate &edge : request.placementInput.inplaceCandidates)
    os << "UB12 allow " << edge.inputSlot << ' ' << edge.outputSlot << ' '
       << edge.eventIndex << '\n';
}

} // namespace

mlir::LogicalResult StorageSlotBuilder::buildGroups(
    mlir::func::FuncOp func, llvm::ArrayRef<mlir::Value> roots,
    llvm::ArrayRef<BufferBinding> bindings,
    llvm::SmallVectorImpl<StorageGroup> &groups) const {
  // Preserve reservation order for equal-size requests. Binding A into B
  // keeps B's position, even when a third root subsequently joins B.
  llvm::DenseMap<mlir::Value, size_t> groupFor;
  groups.reserve(roots.size());
  for (mlir::Value root : roots) {
    if (!groupFor.try_emplace(root, groups.size()).second)
      return func.emitError("duplicate root in reservation order");
    groups.emplace_back().members.push_back(root);
  }
  for (const auto &binding : bindings) {
    auto source = binding.sourceBuffer, target = binding.targetBuffer;
    if (source == target || !groupFor.contains(source) ||
        !groupFor.contains(target))
      return func.emitError("invalid control-flow binding");

    size_t sourceIndex = groupFor.at(source), targetIndex = groupFor.at(target);
    if (sourceIndex == targetIndex)
      continue;
    auto &sourceMembers = groups[sourceIndex].members;
    auto &targetMembers = groups[targetIndex].members;
    targetMembers.insert(targetMembers.begin(), sourceMembers.begin(),
                         sourceMembers.end());
    for (mlir::Value root : sourceMembers)
      groupFor.find(root)->second = targetIndex;
    sourceMembers.clear();
  }
  llvm::erase_if(
      groups, [](const StorageGroup &group) { return group.members.empty(); });
  return mlir::success();
}

mlir::LogicalResult
StorageSlotBuilder::expandSlots(mlir::func::FuncOp func,
                                llvm::ArrayRef<StorageGroup> groups,
                                PlacementRequest &request) const {
  uint64_t allocationUnitBytes = request.allocationUnitBytes;
  auto &storageSlots = request.placementInput.slots;
  auto appendRotations = [&](const StorageGroup &group) -> mlir::LogicalResult {
    // Bound allocations share a single slot. Checking just the first root
    // would silently drop a later member's rotation request.
    if (group.members.size() > 1) {
      if (llvm::any_of(group.members, [&](mlir::Value root) {
            return bufferLiveness.getNumSlots(root) != 1;
          }))
        return func.emitError()
               << "cannot bind independent "
               << getLocalMemoryName(request.space) << " rotations";
      return mlir::success();
    }

    auto root = group.members.front();
    auto count = bufferLiveness.getNumSlots(root);
    auto &slots = request.slotIndicesByBuffer.find(root)->second;
    for (uint32_t j = 1; j < count; ++j) {
      slots.push_back(storageSlots.size());
      StorageSlot copy = storageSlots[slots.front()];
      storageSlots.push_back(std::move(copy));
    }
    return mlir::success();
  };

  for (const auto &group : groups) {
    SlotIndex id = storageSlots.size();
    auto &slot = storageSlots.emplace_back();
    slot.alignmentBytes = allocationUnitBytes;
    slot.lifetimes.reserve(group.members.size());
    for (mlir::Value root : group.members) {
      const auto &info = *bufferLiveness.getBufferInfo(root);
      auto alloc = root.getDefiningOp<mlir::memref::AllocOp>();
      uint64_t align = alloc.getAlignment().value_or(1);
      if (!llvm::isPowerOf2_64(align))
        return alloc.emitError()
               << "unsupported " << getLocalMemoryName(request.space)
               << " alignment";
      if (!info.spanBits && bufferLiveness.getNumSlots(root) > 1)
        return alloc.emitError("unsupported multi-buffered empty allocation");
      auto size = getSlotSizeBytes(info.spanBits, allocationUnitBytes);
      if (!size)
        return alloc.emitError()
               << "invalid " << getLocalMemoryName(request.space)
               << " allocation size";
      if (request.space != AddressSpace::UB) {
        auto count = bufferLiveness.getNumSlots(root);
        auto capacity = request.placementInput.capacityBytes;
        if (!info.spanBits || !*size)
          return alloc.emitError("invalid Cube allocation size");
        if (count > capacity / *size)
          return alloc.emitError()
                 << getLocalMemoryName(root) << " capacity exceeded: " << count
                 << " slots of " << *size << " bytes, capacity " << capacity
                 << " bytes";
      }
      slot.sizeBytes = std::max(slot.sizeBytes, *size);
      slot.alignmentBytes = std::max(slot.alignmentBytes, align);
      slot.memoryUnique |= info.memoryUnique;
      slot.lifetimes.push_back(request.bufferLifetimes.at(root));
      if (!request.slotIndicesByBuffer
               .try_emplace(root, llvm::SmallVector<SlotIndex, 2>{id})
               .second)
        return func.emitError()
               << "duplicate " << getLocalMemoryName(request.space) << " root";
    }
    mergeLifetimes(slot.lifetimes);
    if (request.space != AddressSpace::UB &&
        mlir::failed(appendRotations(group)))
      return mlir::failure();
  }

  // UB lists all primary slots first. Cube keeps each primary slot next to
  // its extra slots because First Fit can produce a different layout if we
  // change the input order.
  if (request.space == AddressSpace::UB)
    for (const auto &group : groups)
      if (mlir::failed(appendRotations(group)))
        return mlir::failure();
  return mlir::success();
}

mlir::FailureOr<PlacementRequest> StorageSlotBuilder::buildPlacementRequest(
    llvm::ArrayRef<BufferBinding> bindings, MemorySpaceInfo memory,
    InplaceMode mode) const {
  auto func = bufferLiveness.getFunction();
  const auto space = memory.space;
  if (!memory.hasValidAllocationUnit())
    return func.emitError()
           << "invalid " << getLocalMemoryName(space) << " allocation quantum";
  PlacementRequest request;
  request.space = space;
  request.placementInput.capacityBytes = memory.capacityBytes;
  request.allocationUnitBytes = memory.allocationUnitBytes;
  for (const auto &binding : bindings) {
    auto source = getOptionalHIVMAddressSpace(binding.sourceBuffer.getType());
    auto target = getOptionalHIVMAddressSpace(binding.targetBuffer.getType());
    if (source != target || !source)
      return func.emitError("invalid cross-domain binding");
    if (*source == space)
      request.bindings.push_back(binding);
  }
  auto checkRoot = [&](mlir::Value root) -> mlir::LogicalResult {
    if (getOptionalHIVMAddressSpace(root.getType()) != space)
      return mlir::success();
    auto life = bufferLiveness.getBufferLifetime(root);
    if (!life || life->begin < 0 || life->end < life->begin)
      return func.emitError() << "missing or invalid "
                              << getLocalMemoryName(space) << " lifetime";
    request.bufferLifetimes[root] = *life;
    if (space == AddressSpace::UB &&
        bufferLiveness.getNumSlots(root) >
            request.placementInput.capacityBytes / memory.allocationUnitBytes)
      return func.emitError("UB slot count exceeds device capacity");
    return mlir::success();
  };
  if (mlir::failed(bufferLiveness.forEachBufferInAllocOrder(checkRoot)))
    return mlir::failure();

  (void)bufferLiveness.forEachBufferInReservationOrder([&](mlir::Value root) {
    if (request.bufferLifetimes.contains(root))
      request.buffersInReservationOrder.push_back(root);
    return mlir::success();
  });
  llvm::SmallVector<StorageGroup> groups;
  if (mlir::failed(buildGroups(func, request.buffersInReservationOrder,
                               request.bindings, groups)) ||
      mlir::failed(expandSlots(func, groups, request)))
    return mlir::failure();
  if (space == AddressSpace::UB && mode == InplaceMode::Enabled) {
    InplaceAnalysis inplace(func, bufferLiveness);
    if (mlir::failed(inplace.collectInplaceCandidates(
            request.slotIndicesByBuffer,
            request.placementInput.inplaceCandidates)))
      return mlir::failure();
  }
  return request;
}

mlir::LogicalResult analyzeAndVerifyBuffers(BufferLivenessAnalysis &analysis) {
  if (mlir::failed(analysis.run()))
    return mlir::failure();
  // A single static slot must preserve the previous iteration even when
  // ordinary same-event reuse has been disabled.
  return verifyLoopReadBeforeWrite(analysis.getFunction(), analysis);
}

mlir::FailureOr<PlacementRequest>
buildUBPlacementRequest(mlir::func::FuncOp func, bool disableInplace,
                        bool trace) {
  auto walk = func.walk([](mlir::memref::AllocOp alloc) {
    if (!alloc.getType().hasStaticShape() ||
        getOptionalHIVMAddressSpace(alloc.getType()) !=
            mlir::hivm::AddressSpace::UB) {
      alloc.emitError("greedy requires static UB allocations");
      return mlir::WalkResult::interrupt();
    }

    return mlir::WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return mlir::failure();

  BufferLivenessAnalysis bufferLiveness(func);
  if (mlir::failed(analyzeAndVerifyBuffers(bufferLiveness)))
    return mlir::failure();

  auto memoryInfo = getMemorySpaceInfo(func, AddressSpace::UB);
  if (mlir::failed(memoryInfo))
    return mlir::failure();

  auto bindings = collectControlFlowBindings(func, bufferLiveness);
  auto request =
      StorageSlotBuilder(bufferLiveness)
          .buildPlacementRequest(bindings, *memoryInfo,
                                 disableInplace ? InplaceMode::Disabled
                                                : InplaceMode::Enabled);
  if (mlir::failed(request))
    return mlir::failure();
  if (trace)
    printStageTrace(llvm::errs(), bufferLiveness, *request);
  return request;
}

} // namespace mlir::hivm::greedy
