//===- Placement.h - Numeric storage placement ----------------------------===//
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

#ifndef BISHENGIR_HIVM_GREEDY_PLACEMENT_H
#define BISHENGIR_HIVM_GREEDY_PLACEMENT_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace mlir::hivm::greedy {

/// Input preserves request order for Cube. UB supports the other policies.
enum class SlotOrder { Size, Lifetime, Degree, SizeAndDegree, Input };
enum class FitPolicy { FirstFit, BestFit };

/// Order controls which slot is visited next. Fit selects its address.
struct GreedyOptions {
  SlotOrder order = SlotOrder::Size;
  FitPolicy fit = FitPolicy::BestFit;
};

using SlotIndex = size_t;

/// Closed event interval [begin, end]. A root has one interval and a
/// physical slot may have several disjoint intervals. An unrecorded endpoint
/// is -1 during analysis. Placement requires 0 <= begin <= end.
struct LiveInterval {
  int64_t begin = -1;
  int64_t end = -1;

  /// Expand both ends to cover [first, last], including earlier loop entries.
  void include(int64_t first, int64_t last) {
    assert(begin >= 0 && first >= 0 && first <= last);
    begin = std::min(begin, first);
    end = std::max(end, last);
  }
};

/// One aligned byte range occupied over a union of closed event intervals.
/// An empty temporary still receives offset zero and consumes no capacity.
struct StorageSlot {
  uint64_t sizeBytes = 0;
  uint64_t alignmentBytes = 0;
  llvm::SmallVector<LiveInterval, 1> lifetimes;
  bool memoryUnique = false;
};

/// The last read of inputSlot and first write of outputSlot meet at
/// eventIndex. The solver may reuse the exact base if no other use conflicts.
/// Unlike a control-flow binding, this never requires the slots to share.
struct InplaceCandidate {
  SlotIndex inputSlot, outputSlot;
  int64_t eventIndex;
};

/// Plan one address space in bytes. In-place candidates index into slots.
struct PlacementInput {
  llvm::SmallVector<StorageSlot> slots;
  uint64_t capacityBytes = 0;
  llvm::SmallVector<InplaceCandidate, 2> inplaceCandidates = {};
};

/// Offsets in input order and the highest exclusive end in bytes.
struct PlacementResult {
  llvm::SmallVector<uint64_t> offsetsBytes;
  uint64_t peakBytes = 0;
};

/// The selected policy failed at this slot. This does not prove infeasibility.
class NoFitFound : public llvm::ErrorInfo<NoFitFound> {
public:
  static char ID;
  NoFitFound(SlotIndex index, uint64_t sizeBytes, uint64_t capacityBytes,
             uint64_t unsharedLiveBytes)
      : index(index), sizeBytes(sizeBytes), capacityBytes(capacityBytes),
        unsharedLiveBytes(unsharedLiveBytes) {}

  void log(llvm::raw_ostream &os) const override;
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

  SlotIndex index;
  uint64_t sizeBytes, capacityBytes, unsharedLiveBytes;
};

class GreedyStoragePlanner {
public:
  /// Place nonempty slots once in policy order. Return the first failure.
  llvm::Expected<PlacementResult> plan(const PlacementInput &placementInput,
                                       GreedyOptions options) const;
};

} // namespace mlir::hivm::greedy
#endif
