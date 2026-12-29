//===- Liveness.cpp - Local buffer aliases and lifetimes ------------------===//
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
#include "LocalMemoryUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/OptMemPlanForPipeline.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExtImpl.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#define DEBUG_TYPE "hivm-greedy-plan-memory"

namespace mlir::hivm::greedy {

/// Returns the physical span in bits from the allocation base,
/// including the static offset and internal padding, before device alignment.
/// Returns zero for a supported static empty shape. Returns std::nullopt
/// for unsupported element types, dynamic shapes, unrepresentable nonempty
/// layouts, or overflow.
std::optional<uint64_t> getAllocationSpanInBits(mlir::MemRefType type) {
  if (!type.hasStaticShape() || !type.getElementType().isIntOrFloat())
    return std::nullopt;
  if (llvm::is_contained(type.getShape(), int64_t{0}))
    return 0;

  uint64_t spanElements = 1;
  if (type.getLayout().isIdentity()) {
    for (int64_t dim : type.getShape()) {
      auto product = llvm::checkedMulUnsigned(spanElements, uint64_t(dim));
      if (!product)
        return std::nullopt;
      spanElements = *product;
    }
  } else {
    llvm::SmallVector<int64_t> strides;
    int64_t offsetElements;
    if (mlir::failed(getStridesAndOffset(type, strides, offsetElements)) ||
        offsetElements < 0)
      return std::nullopt;
    // Count from the base through the last addressed element, inclusive.
    spanElements = uint64_t(offsetElements) + 1;
    for (auto [extent, stride] : llvm::zip_equal(type.getShape(), strides)) {
      if (stride < 0)
        return std::nullopt;
      auto nextSpan = llvm::checkedMulAddUnsigned(
          uint64_t(extent - 1), uint64_t(stride), spanElements);
      if (!nextSpan)
        return std::nullopt;
      spanElements = *nextSpan;
    }
  }
  return llvm::checkedMulUnsigned(spanElements,
                                  uint64_t(type.getElementTypeBitWidth()));
}

// Precondition at the adapter: the device quantum is byte-addressable.
std::optional<uint64_t> getSlotSizeBytes(uint64_t spanBits,
                                         uint64_t allocationUnitBytes) {
  if (!allocationUnitBytes)
    return std::nullopt;
  uint64_t bytes = llvm::divideCeil(spanBits, uint64_t{8});
  return llvm::checkedMulUnsigned(llvm::divideCeil(bytes, allocationUnitBytes),
                                  allocationUnitBytes);
}

BufferAliasAnalysis::BufferAliasAnalysis(mlir::func::FuncOp func) {
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value, 2>> users;
  llvm::SmallVector<mlir::Value> allocations;

  auto link = [&](mlir::Value target, mlir::Value source) {
    if (llvm::isa<mlir::ShapedType>(target.getType()))
      users[source].push_back(target);
  };
  auto linkRange = [&](mlir::ValueRange targets, mlir::ValueRange inputs) {
    for (auto [target, source] : llvm::zip_equal(targets, inputs))
      link(target, source);
  };

  func.walk([&](mlir::Operation *op) {
    if (auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(op)) {
      allocations.push_back(alloc);
    } else if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(op)) {
      auto args = loop.getRegionIterArgs();
      linkRange(args, loop.getInitArgs());
      // An unknown trip count includes both the zero-trip and back edges.
      linkRange(args, loop.getYieldedValues());
      linkRange(loop.getResults(), args);
    } else if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(op)) {
      linkRange(loop.getRegionIterArgs(), loop.getInits());
      linkRange(loop.getRegionIterArgs(), loop.getYieldedValues());
      linkRange(loop.getAfterArguments(), loop.getConditionOp().getArgs());
      linkRange(loop.getResults(), loop.getAfterArguments());
    } else if (auto branch = llvm::dyn_cast<mlir::scf::IfOp>(op)) {
      if (branch.getNumResults()) {
        linkRange(branch.getResults(), branch.thenYield().getOperands());
        linkRange(branch.getResults(), branch.elseYield().getOperands());
      }
    } else if (auto branch = llvm::dyn_cast<mlir::BranchOpInterface>(op)) {
      for (auto [index, successor] : llvm::enumerate(op->getSuccessors())) {
        auto args = branch.getSuccessorOperands(index);
        linkRange(successor->getArguments().drop_front(
                      args.getProducedOperandCount()),
                  args.getForwardedOperands());
      }
    } else {
      for (auto [result, source] : getOperationAliasInfo(op)) {
        link(result, source);
        for (auto &operand : op->getOpOperands())
          if (operand.get() == source)
            forwarding.insert(&operand);
      }
      if (auto dps = llvm::dyn_cast<mlir::DestinationStyleOpInterface>(op))
        for (auto [result, init] :
             llvm::zip(op->getResults(), dps.getDpsInits()))
          if (llvm::isa<mlir::TensorType>(result.getType()))
            link(result, init);
    }
  });

  // Each (root, value) is visited once, including cycles of iter_args.
  // A local root plus a function argument is still ambiguous, even when
  // only one allocation reached the mark.
  auto propagate = [&](mlir::ValueRange seeds, auto visit) {
    llvm::SetVector<mlir::Value> worklist;
    worklist.insert(seeds.begin(), seeds.end());
    for (size_t i = 0; i < worklist.size(); ++i) {
      auto v = worklist[i];
      visit(v);
      auto it = users.find(v);
      if (it != users.end())
        worklist.insert(it->second.begin(), it->second.end());
    }
  };
  llvm::SmallVector<mlir::Value> arguments;
  for (auto arg : func.getArguments())
    if (llvm::isa<mlir::MemRefType>(arg.getType()))
      arguments.push_back(arg);
  propagate(arguments, [&](mlir::Value value) { external.insert(value); });
  for (mlir::Value root : allocations)
    propagate(root, [&](mlir::Value v) {
      allocationsByValue[v].push_back(root);
      valuesByAllocation[root].push_back(v);
    });
}

llvm::ArrayRef<mlir::Value>
BufferAliasAnalysis::getAllocations(mlir::Value value) const {
  auto it = allocationsByValue.find(value);
  return it == allocationsByValue.end()
             ? llvm::ArrayRef<mlir::Value>()
             : llvm::ArrayRef<mlir::Value>(it->second);
}

llvm::ArrayRef<mlir::Value>
BufferAliasAnalysis::getValuesDerivedFrom(mlir::Value root) const {
  auto it = valuesByAllocation.find(root);
  return it == valuesByAllocation.end()
             ? llvm::ArrayRef<mlir::Value>()
             : llvm::ArrayRef<mlir::Value>(it->second);
}

//===----------------------------------------------------------------------===//
// Event collection and function-local state
//===----------------------------------------------------------------------===//

/// Record control-flow information needed to finalize buffer lifetimes
/// and reuse restrictions after event collection.
struct BufferLivenessAnalysis::BufferControlFlowInfo {
  LoopBoundsMap loopBounds;
  RegionExitMap regionExits;
  PreloadMap preloadsByLoop;
  BufferSet controlFlowRoots;
};

/// Number one static traversal and create reservations. The caller owns both
/// outputs so that event pointers remain valid when collection finishes.
class BufferLivenessAnalysis::BufferEventCollector {
public:
  BufferEventCollector(const BufferAliasAnalysis &aliases,
                       const mlir::Liveness &live, BufferLivenessData &data,
                       BufferControlFlowInfo &controlFlow)
      : aliasAnalysis(aliases), live(live), data(data),
        controlFlow(controlFlow) {}

  /// Number operations in region order and record reservations and writes.
  mlir::LogicalResult visitRegion(mlir::Region *region);

private:
  /// Find unreserved outer allocations live at entry and used by the loop.
  llvm::SmallVector<mlir::Value>
  getLoopLiveIns(mlir::LoopLikeOpInterface loopOp);

  /// Number the before and after regions within one pair of loop bounds.
  mlir::LogicalResult visitWhile(mlir::scf::WhileOp whileOp);

  /// Reserve outer live-ins and bracket one static traversal of the body.
  mlir::LogicalResult visitFor(mlir::scf::ForOp forOp);

  /// Number both arms and remember the join for captured allocations.
  mlir::LogicalResult visitIf(mlir::scf::IfOp ifOp);

  /// Bracket a scope so outer reads can extend to its exit.
  mlir::LogicalResult visitScope(mlir::scope::ScopeOp scopeOp);

  /// Append a stable event object in traversal order.
  LivenessEvent *appendEvent(mlir::Operation *op);

  /// Register allocation sizes without reserving storage at the definition.
  mlir::LogicalResult recordAllocation(mlir::memref::AllocOp alloc);

  /// Classify possible writes or reject an unsupported local access.
  mlir::LogicalResult recordAccess(LivenessEvent *event);

  /// Record the first possible write and ensure storage is reserved.
  void recordBufferWrite(LivenessEvent *event, mlir::Value root);

  /// Resolve and reserve all workspace roots required by this operation.
  mlir::LogicalResult recordScratch(LivenessEvent *event);

  /// Record a multi-buffer request and diagnose conflicting marks.
  mlir::LogicalResult recordSlotRequest(mlir::annotation::MarkOp markOp,
                                        mlir::Value memrefVal);

  /// Check the allocation's memory space against the local planning rules.
  mlir::LogicalResult checkLocalAllocation(mlir::Operation *op) const;

  /// Associate a preload with its owning loop or diagnose a missing loop.
  mlir::LogicalResult recordPreload(mlir::annotation::MarkOp markOp,
                                    mlir::memref::AllocOp allocOp);

  /// Resolve allocation constraints without extending a data lifetime.
  mlir::LogicalResult processMark(mlir::annotation::MarkOp markOp);

  /// Reserve simultaneous live-ins in deterministic slot order.
  void reserveLoopLiveIns(LivenessEvent *entry, mlir::LoopLikeOpInterface loop);

  /// Create a one-event interval only on the first reservation of this root.
  void reserveBuffer(LivenessEvent *event, mlir::Value buffer);

  /// Remember control-flow origins even when their definitions come later.
  void recordControlFlowRoots(mlir::Operation *op);

  static void
  orderSimultaneousReservations(llvm::MutableArrayRef<mlir::Value> roots);

  const BufferAliasAnalysis &aliasAnalysis;
  const mlir::Liveness &live;
  BufferLivenessData &data;
  BufferControlFlowInfo &controlFlow;
};

mlir::LogicalResult BufferLivenessAnalysis::run() {
  mlir::Liveness live(func);
  BufferControlFlowInfo controlFlow;
  {
    BufferEventCollector collector(aliasAnalysis, live, data, controlFlow);
    if (mlir::failed(collector.visitRegion(&func.getBody())))
      return mlir::failure();
  }

  extendLifetimesForBufferAccesses(controlFlow.regionExits);
  preserveContentsAcrossBlocks(live);
  extendLoopCarriedBufferLifetimes(controlFlow.loopBounds);
  extendPreloadBufferLifetimes(controlFlow.loopBounds,
                               controlFlow.preloadsByLoop);
  markControlFlowRoots(controlFlow.controlFlowRoots);
  return mlir::success();
}

void BufferLivenessAnalysis::markControlFlowRoots(const BufferSet &roots) {
  for (mlir::Value root : roots)
    if (auto it = data.bufferInfos.find(root); it != data.bufferInfos.end())
      it->second.isControlFlow = true;
}

namespace {
enum class BufferAccess { None, Read, Write, ReadWrite, Unknown };

bool isSkippableOp(mlir::Operation *op) {
  if (llvm::isa<mlir::hivm::PointerCastOp>(op) && isOpTouchSsbufferOnly(op)) {
    return true;
  }

  return llvm::isa<mlir::func::ReturnOp, mlir::scf::YieldOp,
                   mlir::scf::ConditionOp, mlir::memref::DimOp,
                   mlir::hivm::DCCIOp, mlir::scope::ReturnOp>(op);
}

mlir::LogicalResult checkUnknownAccess(mlir::Operation *op) {
  if (isSkippableOp(op)) {
    return mlir::success();
  }
  if (llvm::any_of(getOpTouchBuffer(op), [&](mlir::Value value) {
        return isLocalBufferForMemoryPlanning(GetBufferSpaceAttr(value),
                                              /*enableMmadL0Planning=*/false);
      })) {
    op->emitError("PlanMemory Fail : Unrecognized type of Operation touches "
                  "local buffer!");
    return mlir::failure();
  }
  return mlir::success();
}

/// Decide per operand before falling back to value-based forwarding. A
/// reshape may pass the same value as both its base and its shape.
BufferAccess classifyBufferAccess(mlir::OpOperand &operand,
                                  const BufferAliasAnalysis &aliasAnalysis) {
  auto *op = operand.getOwner();
  if (!llvm::isa<mlir::ShapedType>(operand.get().getType()))
    return BufferAccess::None;

  // reshape forwards its data buffer, but reads the dimensions stored in
  // the shape buffer. Test the position even if both operands alias.
  if (llvm::isa<mlir::memref::ReshapeOp>(op))
    return operand.getOperandNumber() == 1 ? BufferAccess::Read
                                           : BufferAccess::None;
  if (llvm::isa<mlir::memref::LoadOp, mlir::hivm::DebugOp>(op))
    return BufferAccess::Read;
  if (llvm::isa<mlir::memref::StoreOp>(op))
    return BufferAccess::Write;
  if (auto dps = llvm::dyn_cast<mlir::DestinationStyleOpInterface>(op))
    return dps.isDpsInit(&operand) ? BufferAccess::ReadWrite
                                   : BufferAccess::Read;
  if (llvm::isa<mlir::func::CallOp, mlir::gpu::LaunchFuncOp>(op))
    return BufferAccess::ReadWrite;
  if (aliasAnalysis.isForwardingSourceValue(operand) || isSkippableOp(op) ||
      llvm::isa<mlir::cf::BranchOp, mlir::cf::CondBranchOp,
                mlir::annotation::MarkOp, mlir::arith::SelectOp,
                mlir::scf::ForOp, mlir::scf::WhileOp, mlir::scf::IfOp,
                mlir::scope::ScopeOp>(op))
    return BufferAccess::None;
  return BufferAccess::Unknown;
}

} // namespace

/// A use in a nested region keeps an enclosing allocation live through
/// that region's exit. For example, "read A; write tmp" in a loop must
/// preserve an outer A for the next iteration, even when the only later
/// SSA use of A is memref.dim. An A allocated in the body is local to it.
int64_t
BufferLivenessAnalysis::getAccessEnd(mlir::Value root,
                                     const LivenessEvent &access,
                                     const RegionExitMap &regionExits) const {
  int64_t end = access.index;
  auto *definition = root.getDefiningOp();
  for (auto *parent = access.operation->getParentOp();
       parent && !parent->isAncestor(definition);
       parent = parent->getParentOp()) {
    auto exit = regionExits.find(parent);
    if (exit != regionExits.end())
      end = exit->second;
  }
  return end;
}

/// Merge actual storage accesses from all blocks into their possible owners.
/// Forwarding a view and querying its shape do not access the stored data.
void BufferLivenessAnalysis::extendLifetimesForBufferAccesses(
    const RegionExitMap &regionExits) {
  for (const auto &event : data.events) {
    auto *op = event->operation;
    for (auto &operand : op->getOpOperands()) {
      if (classifyBufferAccess(operand, aliasAnalysis) == BufferAccess::None)
        continue;
      for (mlir::Value root : aliasAnalysis.getAllocations(operand.get())) {
        auto it = data.bufferLifetimes.find(root);
        if (it != data.bufferLifetimes.end()) {
          auto end = getAccessEnd(root, *event, regionExits);
          LLVM_DEBUG(llvm::dbgs() << "access root " << root << " operand "
                                  << operand.getOperandNumber() << " events "
                                  << event->index << ".." << end << "\n");
          it->second.include(event->index, end);
        }
      }
    }
  }
}

namespace {

/// Project nested accesses onto each enclosing CFG. Entry and exit are
/// inclusive event indices of the first and last operations in a block.
struct BlockAccesses {
  LiveInterval bounds;
  llvm::DenseSet<mlir::Value> reads, writes, liveIn, liveOut;
};

using BlockAccessMap = llvm::DenseMap<mlir::Block *, BlockAccesses>;

/// Traverse only edges that can carry a handle to this allocation. MLIR
/// treats a block argument as defined at entry, so also account for the
/// branch operands that supply it.
static bool carriesRoot(const BlockAccessMap &blocks, mlir::Block *from,
                        mlir::Block *to, mlir::Value root) {
  return blocks.at(from).liveOut.contains(root) ||
         blocks.at(to).liveIn.contains(root);
}

/// Keep both ends of each edge on a possible write-to-read path. A store
/// can update only part of a buffer, so it never kills earlier contents.
/// In entry -> tmp -> use, moving the first write into use allows tmp to
/// reuse the storage even though its SSA handle is live throughout.
static void preserveWrittenContents(const BlockAccessMap &blocks,
                                    mlir::Value root, LiveInterval &life) {
  llvm::SetVector<mlir::Block *> written, needed;
  for (const auto &[block, accesses] : blocks) {
    if (accesses.writes.contains(root))
      written.insert(block);
    if (accesses.reads.contains(root))
      needed.insert(block);
  }

  for (size_t i = 0; i < written.size(); ++i) {
    auto *from = written[i];
    for (auto *to : from->getSuccessors())
      if (carriesRoot(blocks, from, to, root))
        written.insert(to);
  }

  for (size_t i = 0; i < needed.size(); ++i) {
    auto *to = needed[i];
    for (auto *from : to->getPredecessors()) {
      if (!written.contains(from) || !carriesRoot(blocks, from, to, root))
        continue;
      auto exit = blocks.at(from).bounds.end;
      auto entry = blocks.at(to).bounds.begin;
      LLVM_DEBUG(llvm::dbgs() << "preserve " << root << " across CFG edge "
                              << exit << " -> " << entry << "\n");
      life.include(std::min(entry, exit), std::max(entry, exit));
      needed.insert(from);
    }
  }
}

} // namespace

void BufferLivenessAnalysis::preserveContentsAcrossBlocks(
    const mlir::Liveness &live) {
  BlockAccessMap blocks;
  for (const auto &event : data.events) {
    auto *op = event->operation;
    for (auto *parent = op; parent && parent != func.getOperation();
         parent = parent->getParentOp()) {
      auto *block = parent->getBlock();
      if (block->getParent()->hasOneBlock())
        continue;

      auto [it, inserted] = blocks.try_emplace(block);
      auto &accesses = it->second;
      if (inserted)
        accesses.bounds.begin = event->index;
      accesses.bounds.end = event->index;
      for (auto &operand : op->getOpOperands()) {
        auto access = classifyBufferAccess(operand, aliasAnalysis);
        if (access == BufferAccess::None)
          continue;
        for (auto root : aliasAnalysis.getAllocations(operand.get())) {
          if (access != BufferAccess::Write)
            accesses.reads.insert(root);
          if (access != BufferAccess::Read)
            accesses.writes.insert(root);
        }
      }
    }
  }
  if (blocks.empty())
    return;

  auto collectRoots = [&](const auto &values, auto &roots) {
    for (mlir::Value value : values) {
      auto owners = aliasAnalysis.getAllocations(value);
      roots.insert(owners.begin(), owners.end());
    }
  };
  for (auto &[block, accesses] : blocks) {
    collectRoots(live.getLiveIn(block), accesses.liveIn);
    collectRoots(block->getArguments(), accesses.liveIn);
    collectRoots(live.getLiveOut(block), accesses.liveOut);
  }
  for (auto &item : data.bufferLifetimes)
    preserveWrittenContents(blocks, item.first, item.second);
}

mlir::WalkResult forEachLoopCarriedValue(
    mlir::Operation *loop,
    llvm::function_ref<mlir::WalkResult(LoopCarriedValue)> visit) {
  auto enumerate = [&](mlir::ValueRange init, mlir::ValueRange args,
                       mlir::ValueRange yielded) -> mlir::WalkResult {
    for (unsigned i = 0; i < args.size(); ++i)
      if (visit({init[i], args[i], yielded[i], i}).wasInterrupted())
        return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  };
  if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(loop))
    return enumerate(forOp.getInitArgs(), forOp.getRegionIterArgs(),
                     forOp.getYieldedValues());
  if (auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(loop))
    return enumerate(whileOp.getInits(), whileOp.getRegionIterArgs(),
                     whileOp.getYieldedValues());
  return mlir::WalkResult::advance();
}

// The iter argument has both the initial and backedge origins, even if the
// condition only forwards a scalar to the after region.
static void forEachControlRoot(mlir::Operation *op,
                               const BufferAliasAnalysis &aliasAnalysis,
                               llvm::function_ref<void(mlir::Value)> visit) {
  for (mlir::Value result : op->getResults())
    llvm::for_each(aliasAnalysis.getAllocations(result), visit);
  forEachLoopCarriedValue(op, [&](LoopCarriedValue carried) {
    llvm::for_each(aliasAnalysis.getAllocations(carried.iterArg), visit);
    return mlir::WalkResult::advance();
  });
}

void BufferLivenessAnalysis::extendLoopCarriedBufferLifetimes(
    const LoopBoundsMap &loopBounds) {
  for (auto loop : loopBounds) {
    auto &op = loop.first;
    auto &bounds = loop.second;
    forEachControlRoot(op, aliasAnalysis, [&](mlir::Value root) {
      auto it = data.bufferLifetimes.find(root);
      if (it != data.bufferLifetimes.end() &&
          op->isAncestor(root.getDefiningOp()))
        it->second.include(bounds.entry, bounds.exit);
    });
  }
}

void BufferLivenessAnalysis::extendPreloadBufferLifetimes(
    const LoopBoundsMap &loopBounds, const PreloadMap &preloadsByLoop) {
  for (const auto &item : preloadsByLoop) {
    auto loop = loopBounds.find(item.first);
    for (mlir::Value root : item.second) {
      // One root may have marks in several loops. Record the restriction
      // once and include every known loop without inventing a reservation.
      auto info = data.bufferInfos.find(root);
      if (info == data.bufferInfos.end())
        continue;
      info->second.isPreloaded = true;
      if (loop == loopBounds.end())
        continue;
      auto it = data.bufferLifetimes.find(root);
      if (it != data.bufferLifetimes.end())
        it->second.include(loop->second.entry, loop->second.exit);
    }
  }
}

mlir::LogicalResult BufferLivenessAnalysis::forEachBufferInReservationOrder(
    llvm::function_ref<mlir::LogicalResult(mlir::Value)> visit) const {
  for (mlir::Value root : data.reservationOrder)
    if (mlir::failed(visit(root)))
      return mlir::failure();
  return mlir::success();
}

mlir::LogicalResult BufferLivenessAnalysis::forEachBufferInAllocOrder(
    llvm::function_ref<mlir::LogicalResult(mlir::Value)> visit) const {
  for (const auto &item : data.bufferInfos)
    if (mlir::failed(visit(item.first)))
      return mlir::failure();
  return mlir::success();
}

void BufferLivenessAnalysis::BufferEventCollector::recordControlFlowRoots(
    mlir::Operation *op) {
  forEachControlRoot(op, aliasAnalysis, [&](mlir::Value root) {
    controlFlow.controlFlowRoots.insert(root);
  });
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::visitRegion(
    mlir::Region *region) {
  auto result =
      region->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(op)) {
          return mlir::failed(visitIf(ifOp)) ? mlir::WalkResult::interrupt()
                                             : mlir::WalkResult::skip();
        } else if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(op)) {
          return mlir::failed(visitFor(forOp)) ? mlir::WalkResult::interrupt()
                                               : mlir::WalkResult::skip();
        } else if (auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(op)) {
          return mlir::failed(visitWhile(whileOp))
                     ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::skip();
        } else if (auto scopeOp = llvm::dyn_cast<mlir::scope::ScopeOp>(op)) {
          return mlir::failed(visitScope(scopeOp))
                     ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::skip();
        }

        auto *event = appendEvent(op);
        if (auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(op)) {
          if (mlir::failed(checkLocalAllocation(op))) {
            return mlir::WalkResult::interrupt();
          }
          if (mlir::failed(recordAllocation(alloc)))
            return mlir::WalkResult::interrupt();
          return mlir::WalkResult::advance();
        }

        if (mlir::failed(recordAccess(event)))
          return mlir::WalkResult::interrupt();
        return mlir::WalkResult::advance();
      });

  return mlir::failure(result.wasInterrupted());
}

/// Record possible writes as we number operations. Reads are merged later,
/// when all allocations (including loop backedges) have been visited.
mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::recordAccess(
    LivenessEvent *event) {
  auto *op = event->operation;
  if (auto mark = llvm::dyn_cast<mlir::annotation::MarkOp>(op))
    return processMark(mark);
  if (auto select = llvm::dyn_cast<mlir::arith::SelectOp>(op)) {
    recordControlFlowRoots(select);
    return mlir::success();
  }

  for (auto &operand : op->getOpOperands()) {
    switch (classifyBufferAccess(operand, aliasAnalysis)) {
    case BufferAccess::None:
    case BufferAccess::Read:
      break;
    case BufferAccess::Write:
    case BufferAccess::ReadWrite:
      for (mlir::Value root : aliasAnalysis.getAllocations(operand.get()))
        recordBufferWrite(event, root);
      break;
    case BufferAccess::Unknown:
      return checkUnknownAccess(op);
    }
  }
  return recordScratch(event);
}

LivenessEvent *
BufferLivenessAnalysis::BufferEventCollector::appendEvent(mlir::Operation *op) {
  assert(data.events.size() <= static_cast<size_t>(INT64_MAX) &&
         "event index overflow");
  auto event = std::make_unique<LivenessEvent>(
      op, static_cast<int64_t>(data.events.size()));
  data.events.push_back(std::move(event));
  return data.events.back().get();
}

//===----------------------------------------------------------------------===//
// Loop-carried values and region results
//===----------------------------------------------------------------------===//

/// Number the body once between two events for the same scf.for.
///   0 entry -> 1 load -> 2 vadd -> 3 store -> 4 scf.yield -> 5 exit
/// Entry reserves outer live-ins without recording a write. Backedge
/// values must remain live through the exit.
mlir::LogicalResult
BufferLivenessAnalysis::BufferEventCollector::visitFor(mlir::scf::ForOp forOp) {
  auto *entry = appendEvent(forOp.getOperation());
  reserveLoopLiveIns(entry, forOp);
  recordControlFlowRoots(forOp);
  if (mlir::failed(visitRegion(&forOp.getRegion())))
    return mlir::failure();
  auto *exit = appendEvent(forOp.getOperation());
  controlFlow.loopBounds[forOp] = {entry->index, exit->index};
  controlFlow.regionExits[forOp] = exit->index;
  return mlir::success();
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::visitWhile(
    mlir::scf::WhileOp whileOp) {
  auto *entry = appendEvent(whileOp.getOperation());
  reserveLoopLiveIns(entry, whileOp);
  recordControlFlowRoots(whileOp);
  if (mlir::failed(visitRegion(&whileOp.getBefore())))
    return mlir::failure();
  if (mlir::failed(visitRegion(&whileOp.getAfter())))
    return mlir::failure();
  auto *exit = appendEvent(whileOp.getOperation());
  controlFlow.loopBounds[whileOp] = {entry->index, exit->index};
  controlFlow.regionExits[whileOp] = exit->index;
  return mlir::success();
}

mlir::LogicalResult
BufferLivenessAnalysis::BufferEventCollector::visitIf(mlir::scf::IfOp ifOp) {
  (void)appendEvent(ifOp.getOperation());
  recordControlFlowRoots(ifOp);
  if (mlir::failed(visitRegion(&ifOp.getThenRegion())))
    return mlir::failure();
  // With no else block, the end of the then region is also the exit.
  auto *exit = appendEvent(ifOp.getOperation());
  if (ifOp.elseBlock()) {
    if (mlir::failed(visitRegion(&ifOp.getElseRegion())))
      return mlir::failure();
    exit = appendEvent(ifOp.getOperation());
  }
  controlFlow.regionExits[ifOp] = exit->index;
  return mlir::success();
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::visitScope(
    mlir::scope::ScopeOp scopeOp) {
  (void)appendEvent(scopeOp.getOperation());
  auto &scopeRegion = scopeOp.getRegion();
  if (mlir::failed(visitRegion(&scopeRegion)))
    return mlir::failure();
  auto *exit = appendEvent(scopeOp.getOperation());
  controlFlow.regionExits[scopeOp] = exit->index;
  return mlir::success();
}

llvm::SmallVector<mlir::Value>
BufferLivenessAnalysis::BufferEventCollector::getLoopLiveIns(
    mlir::LoopLikeOpInterface loopOp) {
  // MLIR supplies the live handles. Several can denote the same allocation,
  // and a handle live across the loop may only be used after it.
  llvm::DenseSet<mlir::Value> liveRoots;
  const auto *block = live.getLiveness(loopOp->getBlock());
  for (mlir::Value value : block->currentlyLiveValues(loopOp.getOperation()))
    for (mlir::Value root : aliasAnalysis.getAllocations(value))
      liveRoots.insert(root);

  // Use allocation order, independent of pointer hashes and unrelated ops.
  llvm::SmallVector<mlir::Value> roots;
  for (const auto &entry : data.bufferInfos) {
    mlir::Value root = entry.first;
    if (!liveRoots.contains(root) || data.bufferLifetimes.contains(root))
      continue;
    auto accessedInLoop = [&](mlir::Value alias) {
      return llvm::any_of(alias.getUses(), [&](mlir::OpOperand &use) {
        return loopOp->isAncestor(use.getOwner()) &&
               classifyBufferAccess(use, aliasAnalysis) != BufferAccess::None;
      });
    };
    if (llvm::any_of(aliasAnalysis.getValuesDerivedFrom(root), accessedInLoop))
      roots.push_back(root);
  }
  return roots;
}

mlir::LogicalResult
BufferLivenessAnalysis::BufferEventCollector::recordSlotRequest(
    mlir::annotation::MarkOp markOp, mlir::Value buffer) {
  auto attr = markOp->getAttr(mlir::hivm::MultiBufferAttr::name);
  if (!attr)
    return mlir::success();
  auto value = llvm::dyn_cast<mlir::IntegerAttr>(attr);
  if (!value || !value.getValue().isSignedIntN(64) || value.getInt() <= 0 ||
      value.getInt() > UINT32_MAX)
    return markOp.emitError("invalid multi-buffer slot count");

  uint32_t count = static_cast<uint32_t>(value.getInt());
  auto [it, inserted] = data.slotRequests.try_emplace(
      buffer, SlotRequest{count, markOp.getLoc()});
  if (!inserted && it->second.numSlots != count) {
    auto error = markOp.emitError();
    error << "conflicting " << getLocalMemoryName(buffer)
          << " slot requests: " << count;
    error.attachNote(it->second.firstMarkLoc)
        << "first requested " << it->second.numSlots;
    return mlir::failure();
  }
  return mlir::success();
}

mlir::LogicalResult
BufferLivenessAnalysis::BufferEventCollector::checkLocalAllocation(
    mlir::Operation *op) const {
  auto allocOp = llvm::dyn_cast<mlir::memref::AllocOp>(op);
  assert(allocOp && "must be alloc op");
  auto memorySpaceAttr = GetBufferSpaceAttr(allocOp.getResult());

  if (isLocalBufferForMemoryPlanning(memorySpaceAttr,
                                     /*enableMmadL0Planning=*/false)) {
    return mlir::success();
  }
  allocOp.getOperation()->emitError("Alloc buffer not at UB space! ");
  return mlir::failure();
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::recordScratch(
    LivenessEvent *event) {
  auto extra =
      llvm::dyn_cast<mlir::hivm::ExtraBufferOpInterface>(event->operation);
  if (!extra)
    return mlir::success();
  for (mlir::Value scratch : extra.getExtraBuffers()) {
    auto roots = aliasAnalysis.getAllocations(scratch);
    if (roots.empty() || aliasAnalysis.mayAliasExternalBuffer(scratch)) {
      return event->operation->emitError("scratch requires a local allocation");
    }
    for (mlir::Value root : roots) {
      auto it = data.bufferInfos.find(root);
      if (it == data.bufferInfos.end()) {
        return event->operation->emitError("unresolved scratch allocation");
      }
      it->second.isScratch = true;
      recordBufferWrite(event, root);
    }
  }
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// Root registration and reservations
//===----------------------------------------------------------------------===//

mlir::LogicalResult
BufferLivenessAnalysis::BufferEventCollector::recordAllocation(
    mlir::memref::AllocOp alloc) {
  auto root = alloc.getResult();
  if (data.bufferInfos.contains(root))
    return mlir::success();
  auto bits = getAllocationSpanInBits(alloc.getType());
  if (!bits)
    return alloc.emitError() << "unsupported or overflowing "
                             << getLocalMemoryName(root) << " allocation span";
  data.bufferInfos[root].spanBits = *bits;
  return mlir::success();
}

void BufferLivenessAnalysis::BufferEventCollector::
    orderSimultaneousReservations(llvm::MutableArrayRef<mlir::Value> roots) {
  // For buffers reserved at the same event, put stricter alignments first.
  // Two 65568-byte buffers need 32 bytes of padding if the 32-byte aligned
  // buffer goes before the 64-byte aligned one. Keep the original order
  // when both buffers have the same alignment.
  auto alignment = [](mlir::Value root) {
    return root.getDefiningOp<mlir::memref::AllocOp>().getAlignment().value_or(
        1);
  };
  llvm::stable_sort(roots, [&](mlir::Value lhs, mlir::Value rhs) {
    return alignment(lhs) > alignment(rhs);
  });
}

void BufferLivenessAnalysis::BufferEventCollector::reserveLoopLiveIns(
    LivenessEvent *entry, mlir::LoopLikeOpInterface loop) {
  auto roots = getLoopLiveIns(loop);
  orderSimultaneousReservations(roots);
  for (mlir::Value root : roots)
    reserveBuffer(entry, root);
}

void BufferLivenessAnalysis::BufferEventCollector::recordBufferWrite(
    LivenessEvent *event, mlir::Value root) {
  // The iter argument can name a backedge allocation that has not been
  // visited yet. A read of the previous iteration is not its first write.
  auto it = data.bufferInfos.find(root);
  if (it == data.bufferInfos.end())
    return;

  if (!it->second.firstWrite)
    it->second.firstWrite = event;
  reserveBuffer(event, root);
}

void BufferLivenessAnalysis::BufferEventCollector::reserveBuffer(
    LivenessEvent *event, mlir::Value root) {
  if (data.bufferLifetimes
          .try_emplace(root, LiveInterval{event->index, event->index})
          .second)
    data.reservationOrder.push_back(root);
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::recordPreload(
    mlir::annotation::MarkOp markOp, mlir::memref::AllocOp allocOp) {
  auto attr = markOp->getAttr(mlir::hivm::PreloadLocalBufferAttr::name);
  if (!attr) {
    return mlir::success();
  }

  auto loopOp = markOp->getParentOfType<mlir::LoopLikeOpInterface>();
  if (!loopOp) {
    loopOp = allocOp->getParentOfType<mlir::LoopLikeOpInterface>();
  }
  if (!loopOp) {
    return markOp.emitError(
        "preload local buffer must be inside a loop-like op");
  }

  auto allocBuffer = allocOp.getResult();
  controlFlow.preloadsByLoop[loopOp.getOperation()].insert(allocBuffer);
  return mlir::success();
}

mlir::LogicalResult BufferLivenessAnalysis::BufferEventCollector::processMark(
    mlir::annotation::MarkOp markOp) {
  if (!llvm::isa<mlir::MemRefType>(markOp.getSrc().getType())) {
    return mlir::success();
  }
  auto roots = aliasAnalysis.getAllocations(markOp.getSrc());
  bool requiresUniqueRoot =
      markOp->hasAttr(mlir::hivm::MultiBufferAttr::name) ||
      markOp->hasAttr(mlir::hivm::PreloadLocalBufferAttr::name);
  auto space = getOptionalHIVMAddressSpace(markOp.getSrc().getType());
  if (requiresUniqueRoot &&
      (!roots.empty() || space == AddressSpace::UB ||
       space == AddressSpace::L1 || space == AddressSpace::L0C)) {
    auto alloc = utils::tracebackMemRefToAlloc(markOp.getSrc());
    if (roots.size() != 1 ||
        aliasAnalysis.mayAliasExternalBuffer(markOp.getSrc()) || !alloc ||
        roots.front() != alloc->getResult()) {
      return markOp.emitError()
             << getLocalMemoryName(markOp.getSrc())
             << " slot request requires an unambiguous allocation";
    }
    if (mlir::failed(recordSlotRequest(markOp, roots.front())) ||
        mlir::failed(recordPreload(markOp, *alloc)))
      return mlir::failure();
  }

  // Uniqueness is a restriction on every possible owner, not a choice of one.
  if (markOp->hasAttr(mlir::hivm::HIVMMemoryUniqueAttr::getMnemonic()))
    for (mlir::Value root : roots) {
      auto it = data.bufferInfos.find(root);
      if (it == data.bufferInfos.end()) {
        return markOp.emitError("unresolved unique allocation");
      }
      it->second.memoryUnique = true;
    }
  return mlir::success();
}

} // namespace mlir::hivm::greedy
