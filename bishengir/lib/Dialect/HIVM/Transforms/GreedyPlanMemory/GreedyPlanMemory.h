//===- GreedyPlanMemory.h - Local memory plans ----------------------------===//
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

#ifndef BISHENGIR_HIVM_GREEDY_PLAN_MEMORY_H
#define BISHENGIR_HIVM_GREEDY_PLAN_MEMORY_H

#include "LocalMemoryUtils.h"
#include "Placement.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include <memory>
#include <optional>

namespace mlir::hivm::greedy {

//===----------------------------------------------------------------------===//
// Buffer liveness
//===----------------------------------------------------------------------===//

/// Physical span from the allocation base, including static padding and offset.
std::optional<uint64_t> getAllocationSpanInBits(mlir::MemRefType type);

/// Round a bit span up to the device allocation unit in bytes. Reject overflow.
std::optional<uint64_t> getSlotSizeBytes(uint64_t spanBits,
                                         uint64_t allocationUnitBytes);

/// A static position in one traversal. A structured operation may own
/// several events. The analysis owns the events until it is destroyed.
struct LivenessEvent {
  LivenessEvent(mlir::Operation *operation, int64_t index)
      : operation(operation), index(index) {}

  mlir::Operation *operation;
  int64_t index;
};

/// Store allocation properties once per root. Aliases contribute accesses
/// to every root they may reference.
struct BufferInfo {
  uint64_t spanBits = 0;

  // A loop may reserve storage before the first actual write.
  // Check loop-carried overwrites and ensure an in-place output starts
  // writing at the reuse point. Null if no write was observed.
  const LivenessEvent *firstWrite = nullptr;

  // Independent restrictions. A workspace may also be a loop result.
  bool isControlFlow = false;
  bool isScratch = false;
  bool memoryUnique = false;
  bool isPreloaded = false;
};

/// An scf.while backedge and its condition results have independent arities.
struct LoopCarriedValue {
  mlir::Value init, iterArg, yieldedValue;
  unsigned index;
};

/// Visit matching init, iter argument and yield positions until interrupted.
mlir::WalkResult forEachLoopCarriedValue(
    mlir::Operation *loop,
    llvm::function_ref<mlir::WalkResult(LoopCarriedValue)> visit);

/// Track directed storage forwarding in a single unmodified function.
/// A result inherits the origins of its inputs. Two inputs that reach the
/// same result do not inherit each other's later uses.
class BufferAliasAnalysis {
public:
  explicit BufferAliasAnalysis(mlir::func::FuncOp func);

  /// Return the local allocations that may back value. For select(cond, a, b),
  /// both a and b can back the result. Check external origins separately.
  llvm::ArrayRef<mlir::Value> getAllocations(mlir::Value value) const;

  /// Return root and its derived values, including views and loop arguments.
  /// A select result can appear here without the other input appearing here.
  llvm::ArrayRef<mlir::Value> getValuesDerivedFrom(mlir::Value root) const;

  /// Can a memref function argument also reach this value?
  bool mayAliasExternalBuffer(mlir::Value value) const {
    return external.contains(value);
  }

  /// Did the value of this operand match a forwarding source? Another
  /// operand with the same value may still read the buffer contents.
  bool isForwardingSourceValue(mlir::OpOperand &operand) const {
    return forwarding.contains(&operand);
  }

private:
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value, 2>>
      allocationsByValue, valuesByAllocation;
  llvm::DenseSet<mlir::OpOperand *> forwarding;
  llvm::DenseSet<mlir::Value> external;
};

/// Compute storage occupancy for one function without modifying its IR.
/// All returned events, intervals and alias lists borrow this analysis.
class BufferLivenessAnalysis {
public:
  explicit BufferLivenessAnalysis(mlir::func::FuncOp func)
      : aliasAnalysis(func), func(func) {}

  /// Run once before querying results. Reserve roots in event order, then
  /// include actual accesses, contents preserved across CFG edges, loop-carried
  /// values and preloads. A reservation need not coincide with a write.
  mlir::LogicalResult run();

  mlir::func::FuncOp getFunction() const { return func; }

  /// Return the first possible write, or null if no write was observed.
  /// Reservation order determines slot order. Only a write can justify
  /// overwriting a dying input at the same operation.
  ///
  /// In greedy-loop-gen, two live-ins reserve at loop entry 6 and are
  /// written at 7 and 8. In greedy-recurrence, the next value reserves and
  /// is written at 12. Its previous iteration is live from loop entry 5.
  const LivenessEvent *getFirstWrite(mlir::Value root) const {
    const BufferInfo *info = getBufferInfo(root);
    return info ? info->firstWrite : nullptr;
  }

  /// Return the final closed interval, or null if no reservation was made.
  /// A registered allocation with no interval fails slot preparation.
  const LiveInterval *getBufferLifetime(mlir::Value root) const {
    auto it = data.bufferLifetimes.find(root);
    return it == data.bufferLifetimes.end() ? nullptr : &it->second;
  }

  const BufferAliasAnalysis &getAliasAnalysis() const { return aliasAnalysis; }

  /// Return properties for a registered allocation, or null for other values.
  const BufferInfo *getBufferInfo(mlir::Value root) const {
    auto it = data.bufferInfos.find(root);
    return it == data.bufferInfos.end() ? nullptr : &it->second;
  }

  size_t getNumBuffers() const { return data.bufferInfos.size(); }

  /// Return the numbered event, or null for an out-of-range index.
  const LivenessEvent *getEvent(size_t index) const {
    return index < data.events.size() ? data.events[index].get() : nullptr;
  }

  /// Visit roots in order of first reservation, even if a backedge later
  /// moves the start of a lifetime to an earlier event.
  mlir::LogicalResult forEachBufferInReservationOrder(
      llvm::function_ref<mlir::LogicalResult(mlir::Value)> visit) const;

  /// Visit registered roots in allocation order, stopping at the first failure.
  mlir::LogicalResult forEachBufferInAllocOrder(
      llvm::function_ref<mlir::LogicalResult(mlir::Value)> visit) const;

  /// Visit static positions in execution order within each block.
  mlir::LogicalResult forEachEvent(
      llvm::function_ref<mlir::LogicalResult(const LivenessEvent &)> visit)
      const {
    for (const auto &event : data.events)
      if (mlir::failed(visit(*event)))
        return mlir::failure();
    return mlir::success();
  }

  /// Return the requested rotation count, defaulting to a single slot.
  uint32_t getNumSlots(mlir::Value buffer) const {
    auto it = data.slotRequests.find(buffer);
    return it == data.slotRequests.end() ? 1 : it->second.numSlots;
  }

private:
  /// Entry and exit bracket a single static traversal of a loop.
  struct LoopBounds {
    int64_t entry;
    int64_t exit;
  };

  struct SlotRequest {
    uint32_t numSlots;
    mlir::Location firstMarkLoc;
  };

  using LoopBoundsMap = llvm::DenseMap<mlir::Operation *, LoopBounds>;
  using RegionExitMap = llvm::DenseMap<mlir::Operation *, int64_t>;
  using PreloadMap =
      llvm::DenseMap<mlir::Operation *, llvm::SetVector<mlir::Value>>;
  using BufferSet = llvm::DenseSet<mlir::Value>;
  struct BufferControlFlowInfo;
  class BufferEventCollector;

  /// Keep query results alive after collection. firstWrite borrows pointers
  /// into the individually allocated events, never into the vector itself.
  struct BufferLivenessData {
    llvm::SmallVector<std::unique_ptr<LivenessEvent>> events;
    llvm::MapVector<mlir::Value, BufferInfo> bufferInfos;
    llvm::DenseMap<mlir::Value, LiveInterval> bufferLifetimes;
    llvm::SmallVector<mlir::Value> reservationOrder;
    llvm::DenseMap<mlir::Value, SlotRequest> slotRequests;
  };

  /// Project a captured access to the outermost applicable region exit.
  int64_t getAccessEnd(mlir::Value root, const LivenessEvent &access,
                       const RegionExitMap &regionExits) const;

  /// Include all reads and possible writes after every root has been visited.
  void extendLifetimesForBufferAccesses(const RegionExitMap &regionExits);

  /// Protect stored contents along CFG edges regardless of block print order.
  void preserveContentsAcrossBlocks(const mlir::Liveness &live);

  /// Keep backedge allocations live across the entire owning loop.
  void extendLoopCarriedBufferLifetimes(const LoopBoundsMap &loopBounds);

  /// Reserve preloaded roots for their owning loops.
  void extendPreloadBufferLifetimes(const LoopBoundsMap &loopBounds,
                                    const PreloadMap &preloadsByLoop);

  /// Mark late-defined roots once all allocations have been registered.
  void markControlFlowRoots(const BufferSet &roots);

  const BufferAliasAnalysis aliasAnalysis;
  mlir::func::FuncOp func;
  BufferLivenessData data;
};

//===----------------------------------------------------------------------===//
// In-place groups and multi-buffer expansion
//===----------------------------------------------------------------------===//

/// Merge source into target. For [A,C,B], A -> B leaves [C],[A,B].
struct BufferBinding {
  mlir::Value sourceBuffer, targetBuffer;
  // Identify the branch result or loop argument that justified this binding.
  mlir::Operation *controlFlowOp;
  unsigned resultIndex;
};

/// Reject loop updates that may overwrite still-needed data across iterations.
/// Always run for UB and Cube, regardless of the ordinary inplace option.
mlir::LogicalResult
verifyLoopReadBeforeWrite(mlir::func::FuncOp func,
                          const BufferLivenessAnalysis &bufferLiveness);

/// After checking backedges, collect proven same-address bindings for
/// mutually exclusive branches and private loop initial values.
llvm::SmallVector<BufferBinding>
collectControlFlowBindings(mlir::func::FuncOp func,
                           const BufferLivenessAnalysis &bufferLiveness);

//===----------------------------------------------------------------------===//
// Physical slots and pass interfaces
//===----------------------------------------------------------------------===//

/// Byte offsets in rotation order. For A = {4096, 0}, phase 0 uses 4096
/// and phase 1 uses 0. Sorting the addresses would change program behavior.
using BufferToOffsets =
    llvm::DenseMap<mlir::Value, llvm::SmallVector<uint64_t>>;

/// Map each allocation to physical slots in rotation order.
using BufferToSlotIndices =
    llvm::DenseMap<mlir::Value, llvm::SmallVector<SlotIndex, 2>>;

/// Numeric input for one address space and its IR mapping, valid until
/// allocation replacement.
struct PlacementRequest {
  AddressSpace space = AddressSpace::UB;
  PlacementInput placementInput;
  BufferToSlotIndices slotIndicesByBuffer;
  llvm::DenseMap<mlir::Value, LiveInterval> bufferLifetimes;
  llvm::SmallVector<mlir::Value> buffersInReservationOrder;
  llvm::SmallVector<BufferBinding> bindings;
  uint64_t allocationUnitBytes = 0;
};

/// Plan one address space. Include its name in any error message.
mlir::FailureOr<PlacementResult>
computePlacement(mlir::func::FuncOp func, const PlacementRequest &request,
                 GreedyOptions options);

enum class InplaceMode { Disabled, Enabled };

/// Translate analyzed local allocations into independently placeable slots.
class StorageSlotBuilder {
public:
  explicit StorageSlotBuilder(const BufferLivenessAnalysis &bufferLiveness)
      : bufferLiveness(bufferLiveness) {}

  /// Apply bindings, expand rotations and optionally collect same-event reuse.
  mlir::FailureOr<PlacementRequest>
  buildPlacementRequest(llvm::ArrayRef<BufferBinding> bindings,
                        MemorySpaceInfo memory, InplaceMode mode) const;

private:
  /// A nonempty group owns one primary slot. Only a singleton group may
  /// request additional slots for rotation.
  struct StorageGroup {
    llvm::SmallVector<mlir::Value, 2> members;
  };

  /// Build groups in reservation order, keeping the target group's position.
  mlir::LogicalResult
  buildGroups(mlir::func::FuncOp func, llvm::ArrayRef<mlir::Value> roots,
              llvm::ArrayRef<BufferBinding> bindings,
              llvm::SmallVectorImpl<StorageGroup> &groups) const;

  /// Keep UB primaries first and each Cube rotation adjacent to its primary.
  mlir::LogicalResult expandSlots(mlir::func::FuncOp func,
                                  llvm::ArrayRef<StorageGroup> groups,
                                  PlacementRequest &request) const;
  const BufferLivenessAnalysis &bufferLiveness;
};

//===----------------------------------------------------------------------===//
// Writeback and pass orchestration
//===----------------------------------------------------------------------===//

enum class PlannerKind { Vector, Cube, Unchanged };

/// Keep allocations intact until every function has a feasible layout.
struct PendingPlan {
  mlir::func::FuncOp func;
  PlannerKind kind;
  BufferToOffsets offsetsByBuffer;
};

/// Analyze a fresh function and check its loop updates before any bindings.
mlir::LogicalResult analyzeAndVerifyBuffers(BufferLivenessAnalysis &analysis);

/// Check UB eligibility and prepare the request without rewriting the IR.
mlir::FailureOr<PlacementRequest>
buildUBPlacementRequest(mlir::func::FuncOp func, bool disableInplace,
                        bool trace);

/// Map slot offsets to allocations in multi-buffer rotation order.
mlir::FailureOr<BufferToOffsets>
buildWritebackPlan(mlir::func::FuncOp func,
                   const BufferToSlotIndices &slotIndicesByBuffer,
                   llvm::ArrayRef<uint64_t> offsetsBytes);

/// Replace allocations and hoist marked multi-buffer declarations.
mlir::LogicalResult applyPlan(mlir::func::FuncOp func,
                              const BufferToOffsets &offsetsByBuffer);

/// Plan L1 and L0C independently and combine their writeback data.
mlir::FailureOr<BufferToOffsets>
buildCubeWritebackPlan(mlir::func::FuncOp func,
                       mlir::hivm::PlanMemoryStrategy strategy, bool report);

/// Report a computed layout after preparing writeback. Distinguish a
/// rejected rewrite from success while retaining the computed peak.
void reportPlacement(mlir::func::FuncOp func, const PlacementRequest &request,
                     const PlacementResult &placement, bool writebackPrepared);

/// Apply the prepared plans in function order. Stop at the first rewrite error.
mlir::LogicalResult applyPlans(llvm::MutableArrayRef<PendingPlan> pending);

} // namespace mlir::hivm::greedy

#endif
