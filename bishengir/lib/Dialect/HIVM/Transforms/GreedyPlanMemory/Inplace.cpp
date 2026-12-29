//===- Inplace.cpp - UB in-place legality and binding ---------------------===//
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

#include "Inplace.h"
#include "LocalMemoryUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExtImpl.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hivm-greedy-plan-memory"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X)

namespace mlir::hivm::greedy {

namespace {
bool isReusableCastOp(mlir::Value input, mlir::Value output) {
  auto rank = llvm::dyn_cast<mlir::MemRefType>(output.getType()).getRank();
  if (rank > 1 || !util::isLastDimContiguous(output) ||
      !util::isLastDimContiguous(input)) {
    // Only the contiguous 1-D cast supports this overlap.
    return false;
  }
  return true;
}

/// Exclude the predicate when selecting i64 data with an i1 condition.
bool isReusableVSelOp(mlir::hivm::VSelOp &selOp, const mlir::Value &inputRoot) {
  auto condType = getElementTypeOrSelf(selOp.getSrc()[0].getType());
  auto srcType = getElementTypeOrSelf(selOp.getSrc()[1].getType());
  if (srcType.isInteger(64) && condType.isInteger(1)) {
    mlir::Value condOperand = utils::tracebackMemRef(selOp.getSrc()[0]);
    return inputRoot != condOperand;
  }
  return true;
}

/// Apply the additional layout restrictions for a narrowing cast.
bool isReusableNarrowWidth(mlir::Operation *op, mlir::Value input,
                           mlir::Value output) {
  if (llvm::isa<mlir::hivm::VCastOp>(op)) {
    return isReusableCastOp(input, output);
  }
  return true;
}

/// Get the offset in elements. Strided layouts may return the dynamic sentinel.
static std::optional<int64_t> getLayoutOffset(mlir::Value v) {
  auto memrefTy = llvm::dyn_cast<mlir::MemRefType>(v.getType());
  if (!memrefTy)
    return std::nullopt;
  if (auto strided =
          llvm::dyn_cast<mlir::StridedLayoutAttr>(memrefTy.getLayout()))
    return strided.getOffset();
  return 0;
}

/// Check operand offsets before matching the operation kind.
static bool isReusableByOffset(mlir::hivm::HIVMStructuredOp &hivmOp) {
  auto output = hivmOp.getDpsInits().front();
  auto outputOffset = getLayoutOffset(output);
  if (!outputOffset) {
    return false;
  }

  for (mlir::Value in : hivmOp.getDpsInputs()) {
    auto inOffset = getLayoutOffset(in);
    if (!inOffset)
      continue;
    if (*inOffset != *outputOffset) {
      return false;
    }
  }
  return true;
}

// Narrowing casts require the contiguous 1-D implementation.
bool hasCompatibleOperandWidths(mlir::Operation *op,
                                mlir::hivm::HIVMStructuredOp &hivmOp) {
  auto output = hivmOp.getDpsInits().front();
  auto outputBitWidth =
      getElementTypeOrSelf(output.getType()).getIntOrFloatBitWidth();

  for (auto input : hivmOp.getDpsInputs()) {
    auto inputBitWidth =
        getElementTypeOrSelf(input.getType()).getIntOrFloatBitWidth();
    if (inputBitWidth == outputBitWidth)
      return true;
    if (inputBitWidth % outputBitWidth == 0)
      return isReusableNarrowWidth(op, input, output);
  }
  return false;
}

inline bool hasInlineBroadcastOrTransposeAttr(mlir::Operation *op) {
  auto hivmOp = llvm::cast<mlir::hivm::HIVMStructuredOp>(op);
  return hivmOp.existInlineBroadcastLoopDims() ||
         hivmOp.existInlineTransposeLoopDims();
}

// Compound operations may still read their scratch during the final write.
inline bool allowsInplaceWithExtraBuffers(mlir::Operation *op) {
  auto extraBufferOp =
      llvm::dyn_cast_if_present<mlir::hivm::ExtraBufferOpInterface>(op);
  if (!extraBufferOp || extraBufferOp.getExtraBuffers().empty()) {
    return true;
  }
  if (extraBufferOp.getExtraBuffers().size() > 1) {
    return false;
  }
  return extraBufferOp.shouldAllocExtraBufferForScalarOrOTFBrc();
}

/// Compare the operand views, including all broadcast dimensions.
bool haveSameOperandShape(mlir::Operation *op, mlir::Value inputRoot,
                          mlir::Value outputRoot) {
  mlir::Value outputOperand = outputRoot;
  mlir::Value inputOperand = inputRoot;
  for (auto operand : op->getOperands()) {
    if (outputRoot == utils::tracebackMemRef(operand)) {
      outputOperand = operand;
    }
    if (inputRoot == utils::tracebackMemRef(operand)) {
      inputOperand = operand;
    }
  }

  auto outputOperandShapes =
      llvm::cast<mlir::ShapedType>(outputOperand.getType()).getShape();
  auto inputOperandShapes =
      llvm::cast<mlir::ShapedType>(inputOperand.getType()).getShape();
  return outputOperandShapes == inputOperandShapes;
}

/// Check the default PlanMemory operator rules for single-output HIVM.
/// The caller still has to establish compatible storage and access order.
bool canOverwriteOperand(mlir::Operation *op, mlir::Value inputRoot,
                         mlir::Value outputRoot) {
  auto hivmOp = llvm::dyn_cast<mlir::hivm::HIVMStructuredOp>(op);
  if (!hivmOp || hivmOp.getDpsInits().size() != 1 ||
      !isReusableByOffset(hivmOp))
    return false;

  if (llvm::isa<mlir::hivm::VAddOp, mlir::hivm::VSubOp, mlir::hivm::VMaxOp,
                mlir::hivm::VMinOp, mlir::hivm::VOrOp, mlir::hivm::VAndOp,
                mlir::hivm::VMulOp>(op) &&
      !hasInlineBroadcastOrTransposeAttr(op)) {
    return true;
  }

  // Match PlanMemory's default elementwise rules beyond the ISA list.
  if (!allowsInplaceWithExtraBuffers(op))
    return false;

  if (!mlir::hivm::detail::isElemwiseNaryOpImpl(op))
    return false;

  // Transpose changes the access order even when shapes match.
  if (hivmOp.existInlineTransposeLoopDims())
    return false;

  if (hivmOp.existInlineBroadcastLoopDims())
    return haveSameOperandShape(op, inputRoot, outputRoot);

  if (op->hasTrait<mlir::OpTrait::SameOperandsElementType>())
    return true;

  if (auto selOp = llvm::dyn_cast_if_present<mlir::hivm::VSelOp>(op)) {
    return isReusableVSelOp(selOp, inputRoot);
  }

  return hasCompatibleOperandWidths(op, hivmOp);
}

} // namespace

template <mlir::hivm::PIPE Pipe>
bool InplaceAnalysis::isDmaReachable(mlir::Value allocValue) {
  if (auto computedReachable = reachableMap.get<Pipe>(allocValue)) {
    return computedReachable.value();
  }

  if (dmaFirstPipelineOpt.IsDmaBuffer(Pipe, allocValue)) {
    reachableMap.put<Pipe>(allocValue, true);
    LDBG(allocValue << " is reachable to " << stringifyPIPE(Pipe) << "\n");
    return true;
  }

  reachableMap.put<Pipe>(allocValue, false);
  LDBG(allocValue << " is not reachable to " << stringifyPIPE(Pipe) << "\n");
  return false;
}

bool InplaceAnalysis::wouldStallRotation(mlir::Value inputRoot,
                                         mlir::Value outputRoot) {
  // `outputRoot` and `inputRoot` are root allocs from the same event.
  auto outputReachesStore =
      isDmaReachable<mlir::hivm::PIPE::PIPE_MTE3>(outputRoot);
  auto inputReachesLoad =
      isDmaReachable<mlir::hivm::PIPE::PIPE_MTE2>(inputRoot);
  auto loopParent =
      outputRoot.getDefiningOp()->getParentOfType<mlir::LoopLikeOpInterface>();

  // Sharing an address across iterations would add synchronization
  // between the output store (MTE3) and the next input load (MTE2).
  if (outputReachesStore && inputReachesLoad && loopParent) {
    LDBG("can't reuse " << outputRoot << " and " << inputRoot << "\n");
    return true;
  }
  LDBG("can reuse " << outputRoot << " and " << inputRoot << "\n");
  return false;
}

namespace {

//===----------------------------------------------------------------------===//
// Operand permissions and control-flow bindings
//===----------------------------------------------------------------------===//

bool haveSameStaticLayout(mlir::Value input, mlir::Value output) {
  auto in = llvm::dyn_cast<mlir::MemRefType>(input.getType());
  auto out = llvm::dyn_cast<mlir::MemRefType>(output.getType());
  if (!in || !out || !in.hasStaticShape() || in.getShape() != out.getShape())
    return false;

  llvm::SmallVector<int64_t> inputStrides, outputStrides;
  int64_t inputOffset, outputOffset;
  return mlir::succeeded(getStridesAndOffset(in, inputStrides, inputOffset)) &&
         mlir::succeeded(
             getStridesAndOffset(out, outputStrides, outputOffset)) &&
         !inputOffset && !outputOffset && inputStrides == outputStrides &&
         !llvm::is_contained(inputStrides, mlir::ShapedType::kDynamic);
}

// A yield can forward an old reference past the loop even when the yield
// itself precedes the loop. Only ordinary consumers establish privacy.

/// Accept direct consumers that cannot forward a buffer to a later use.
bool isLocalAccess(mlir::Operation *user) {
  return llvm::isa<mlir::memref::LoadOp, mlir::memref::StoreOp,
                   mlir::annotation::MarkOp>(user) ||
         (llvm::isa<mlir::DestinationStyleOpInterface>(user) &&
          user->getNumResults() == 0 && user->getNumRegions() == 0);
}

/// Check that only the loop can observe this initial buffer after entry.
/// A cast before the loop can still escape to a later reader. Require all
/// other users to be local accesses, excluding even forwarding views.
bool isPrivateLoopInit(mlir::Value value, mlir::Operation *boundary) {
  if (!value.getDefiningOp() ||
      value.getDefiningOp()->getBlock() != boundary->getBlock())
    return false;
  return llvm::all_of(value.getUsers(), [&](mlir::Operation *user) {
    if (user == boundary)
      return true;
    auto *parent = boundary->getBlock()->findAncestorOpInBlock(*user);
    return parent && parent != boundary && parent->isBeforeInBlock(boundary) &&
           isLocalAccess(user);
  });
}

//===----------------------------------------------------------------------===//
// Loop backedge safety (shared by UB, L1 and L0C)
//===----------------------------------------------------------------------===//

/// Follow a view or an if result to its consumers. The forwarding operation
/// itself does not establish the last read of the previous iteration.
bool readBeforeWrite(mlir::OpOperand &use, mlir::Operation *writer) {
  mlir::Operation *user = use.getOwner();
  if (llvm::isa<mlir::memref::ExpandShapeOp, mlir::memref::CollapseShapeOp,
                mlir::memref::SubViewOp, mlir::memref::CastOp>(user))
    return llvm::all_of(
        user->getResult(0).getUses(),
        [&](mlir::OpOperand &next) { return readBeforeWrite(next, writer); });
  if (llvm::isa<mlir::scf::YieldOp>(user)) {
    auto branch = llvm::dyn_cast<mlir::scf::IfOp>(user->getParentOp());
    if (!branch)
      return false;
    return llvm::all_of(
        branch.getResult(use.getOperandNumber()).getUses(),
        [&](mlir::OpOperand &next) { return readBeforeWrite(next, writer); });
  }
  if (!isLocalAccess(user))
    return false;
  for (auto *anchor = writer; anchor && anchor->getBlock();
       anchor = anchor->getParentOp()) {
    auto *before = anchor->getBlock()->findAncestorOpInBlock(*user);
    if (before)
      return before != anchor && before->isBeforeInBlock(anchor);
  }
  return false;
}

/// The carried value and the result reaching one yield position. A nested
/// loop may replace both. In a conditional update only the unchanged arm
/// may forward the old value without consuming it.
struct LoopUpdate {
  mlir::Block *body;
  mlir::Value previous;
  mlir::Value next;
  mlir::Operation *forwardingYield = nullptr;
};

/// A zero-trip inner loop must return this position's original value.
/// On repeated updates, only earlier local reads may precede the inner loop.
bool enterNestedLoop(LoopUpdate &update, mlir::scf::ForOp inner, unsigned index,
                     bool repeats) {
  auto previous = update.previous;
  if (inner.getInitArgs()[index] != previous ||
      llvm::count(inner.getInitArgs(), previous) != 1 ||
      !update.next.hasOneUse())
    return false;

  if (repeats) {
    for (auto *user : previous.getUsers()) {
      if (user == inner.getOperation())
        continue;
      if (user->getBlock() != update.body || !user->isBeforeInBlock(inner) ||
          !isLocalAccess(user))
        return false;
    }
  }

  update = {inner.getBody(), inner.getRegionIterArgs()[index],
            inner.getYieldedValues()[index]};
  return llvm::count(inner.getYieldedValues(), update.next) == 1;
}

/// Match a direct update or one returned through an if or scope. Even when
/// two states have identical allocation sets, forwarding the wrong state is
/// not supported. Retain the operand position to distinguish them.
bool resolveLoopUpdate(LoopUpdate &update, mlir::Value root,
                       mlir::Operation *writer, bool repeats) {
  while (auto result = llvm::dyn_cast<mlir::OpResult>(update.next)) {
    auto *owner = result.getOwner();
    if (owner->getBlock() != update.body)
      return false;
    unsigned index = result.getResultNumber();
    if (auto inner = llvm::dyn_cast<mlir::scf::ForOp>(owner)) {
      if (!enterNestedLoop(update, inner, index, repeats))
        return false;
      continue;
    }

    if (auto branch = llvm::dyn_cast<mlir::scf::IfOp>(owner)) {
      auto changed = branch.thenYield();
      auto unchanged = branch.elseYield();
      if (changed.getOperand(index) == update.previous)
        std::swap(changed, unchanged);
      if (!result.hasOneUse() ||
          unchanged.getOperand(index) != update.previous ||
          llvm::count(unchanged.getOperands(), update.previous) != 1 ||
          llvm::count(changed.getOperands(), root) != 1)
        return false;
      update.forwardingYield = unchanged;
      update.next = changed.getOperand(index);
      update.body = changed->getBlock();
    } else if (auto scope = llvm::dyn_cast<mlir::scope::ScopeOp>(owner)) {
      update.body = &scope.getRegion().front();
      auto *term = update.body->getTerminator();
      update.next = term->getOperand(index);
      if (!result.hasOneUse() ||
          llvm::count(term->getOperands(), update.next) != 1)
        return false;
    }
    return update.next == root &&
           root.getDefiningOp()->getBlock() == update.body &&
           writer->getBlock() == update.body;
  }
  return false;
}

/// A binding is optional. If either root needs independent storage,
/// leave the allocations separate and let placement handle them normally.
bool canBindSingleSlot(const BufferLivenessAnalysis &analysis,
                       mlir::Value root) {
  auto *info = analysis.getBufferInfo(root);
  return info && !info->memoryUnique && analysis.getNumSlots(root) == 1 &&
         !info->isPreloaded;
}

/// An internal yield reuses the same allocation across iterations even
/// without an init binding. Reject unmodelled states before checking order.
/// TODO: Model rotating and preloaded loop states explicitly.
llvm::StringRef
getUnsupportedLoopStateReason(const BufferLivenessAnalysis &analysis,
                              mlir::Value root) {
  auto *info = analysis.getBufferInfo(root);
  if (!info)
    return "missing allocation";
  if (info->memoryUnique)
    return "unique loop state is not supported";
  if (analysis.getNumSlots(root) > 1)
    return "multi-buffer loop state is not supported";
  if (info->isPreloaded)
    return "preloaded loop state is not supported";
  return {};
}

/// Prove the absence of a second iteration from constant positive steps.
bool executesAtMostOnce(mlir::scf::ForOp loop) {
  auto lb = getConstantIntValue(loop.getLowerBound());
  auto ub = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  return lb && ub && step && *step > 0 &&
         (*ub <= *lb || uint64_t(*ub) - uint64_t(*lb) <= uint64_t(*step));
}

/// Check the special case where the writer itself reads the previous state.
bool canOverwriteState(mlir::Operation *writer, mlir::Value state,
                       mlir::Value root) {
  return getOptionalHIVMAddressSpace(root.getType()) == AddressSpace::UB &&
         llvm::isa<mlir::hivm::VAddOp, mlir::hivm::VSubOp, mlir::hivm::VMulOp>(
             writer) &&
         haveSameStaticLayout(state, root) &&
         canOverwriteOperand(writer, state, root);
}

// A projected state may be consumed in before. It must not escape through a
// different condition operand or an unmodelled alias into after.
bool isProjectedState(mlir::scf::WhileOp loop, mlir::Value state) {
  return llvm::all_of(state.getUses(), [&](mlir::OpOperand &use) {
    return readBeforeWrite(use, loop.getConditionOp());
  });
}

// Results are a separate channel. An internal root leaving through a
// condition must be the state from this same position. Do not infer this
// from the number of arguments or from equality of memref types.
mlir::LogicalResult
verifyWhileResults(mlir::scf::WhileOp loop,
                   const BufferAliasAnalysis &aliasAnalysis) {
  auto before = loop.getRegionIterArgs();
  for (auto [i, arg] : llvm::enumerate(loop.getConditionOp().getArgs())) {
    if (i < before.size() && arg == before[i])
      continue;
    for (mlir::Value root : aliasAnalysis.getAllocations(arg))
      if (loop->isAncestor(root.getDefiningOp()))
        return loop.emitError()
               << "unproven " << getLocalMemoryName(root)
               << " while backedge at condition argument " << i;
  }
  return mlir::success();
}

/// A static slot represents next[i] and next[i+1]. Giving init a separate
/// slot protects iteration zero only. Not supported: writing next before
/// reading prev in iteration one, even with ordinary in-place reuse off.
/// TODO: Support such recurrences with a proven rotation or explicit copy.
bool readsPrecedeUpdate(const LoopUpdate &update, mlir::Value root,
                        mlir::Operation *writer) {
  for (mlir::OpOperand &use : update.previous.getUses()) {
    auto *user = use.getOwner();
    if (user == update.forwardingYield)
      continue;
    if (user == writer) {
      if (!canOverwriteState(writer, update.previous, root))
        return false;
    } else if (!readBeforeWrite(use, writer)) {
      return false;
    }
  }
  return true;
}

/// A while may project the state away at the condition. Otherwise match
/// the exact condition position before checking uses in the after region.
mlir::LogicalResult verifyWhileUpdate(mlir::scf::WhileOp loop,
                                      LoopCarriedValue carried,
                                      mlir::Value root,
                                      mlir::Operation *writer) {
  auto args = loop.getConditionOp().getArgs();
  unsigned index = carried.index;
  auto *body = &loop.getAfter().front();
  if (carried.yieldedValue != root ||
      llvm::count(loop.getYieldedValues(), root) != 1 ||
      writer->getBlock() != body)
    return loop.emitError()
           << "unproven " << getLocalMemoryName(root) << " while backedge";

  if (isProjectedState(loop, carried.iterArg))
    return mlir::success();
  if (index >= args.size() || args[index] != carried.iterArg ||
      !carried.iterArg.hasOneUse())
    return loop.emitError()
           << "unproven " << getLocalMemoryName(root) << " while backedge";

  LoopUpdate update{body, loop.getAfterArguments()[index], root};
  if (root.getDefiningOp()->getBlock() == body &&
      readsPrecedeUpdate(update, root, writer))
    return mlir::success();
  return writer->emitError()
         << "cannot prove " << getLocalMemoryName(root)
         << " loop read before overwrite at position " << index;
}

/// Validate the recurrence independently of optional init-to-result binding.
mlir::LogicalResult verifyLoopUpdate(mlir::Operation *op,
                                     LoopCarriedValue carried, mlir::Value root,
                                     const BufferLivenessAnalysis &analysis) {
  llvm::StringRef memorySpaceName = getLocalMemoryName(root);
  auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(op);
  auto restriction = getUnsupportedLoopStateReason(analysis, root);
  auto *firstWrite = analysis.getFirstWrite(root);
  if (!restriction.empty() || !firstWrite) {
    auto diag = op->emitError();
    if (whileOp)
      diag << "unproven " << memorySpaceName << " while backedge";
    else
      diag << "unsupported " << memorySpaceName << " recurrence";
    diag.attachNote(root.getLoc())
        << (restriction.empty() ? "no first write for loop update"
                                : restriction);
    return mlir::failure();
  }

  auto *writer = firstWrite->operation;
  if (whileOp)
    return verifyWhileUpdate(whileOp, carried, root, writer);

  auto loop = llvm::cast<mlir::scf::ForOp>(op);
  if (llvm::count(loop.getYieldedValues(), carried.yieldedValue) != 1)
    return op->emitError() << "unsupported " << memorySpaceName
                           << " recurrence";

  LoopUpdate update{loop.getBody(), carried.iterArg, carried.yieldedValue};
  bool repeats = !executesAtMostOnce(loop);
  if (!resolveLoopUpdate(update, root, writer, repeats)) {
    auto diag = writer->emitError();
    diag << "cannot prove " << memorySpaceName
         << " loop read before overwrite at position " << carried.index;
    diag.attachNote(op->getLoc()) << "unsupported loop update path";
    return mlir::failure();
  }
  if (!repeats || readsPrecedeUpdate(update, root, writer))
    return mlir::success();
  return writer->emitError()
         << "cannot prove " << memorySpaceName
         << " loop read before overwrite at position " << carried.index;
}

} // namespace

mlir::LogicalResult
verifyLoopReadBeforeWrite(mlir::func::FuncOp func,
                          const BufferLivenessAnalysis &bufferLiveness) {
  auto status = func.walk([&](mlir::Operation *op) {
    if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(op))
      if (mlir::failed(
              verifyWhileResults(loop, bufferLiveness.getAliasAnalysis())))
        return mlir::WalkResult::interrupt();
    return forEachLoopCarriedValue(op, [&](LoopCarriedValue carried) {
      for (mlir::Value root : bufferLiveness.getAliasAnalysis().getAllocations(
               carried.yieldedValue)) {
        if (!op->isAncestor(root.getDefiningOp()))
          continue;
        if (mlir::failed(verifyLoopUpdate(op, carried, root, bufferLiveness)))
          return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
  });
  return mlir::failure(status.wasInterrupted());
}

//===----------------------------------------------------------------------===//
// Optional control-flow bindings
//===----------------------------------------------------------------------===//

llvm::SmallVector<BufferBinding>
collectControlFlowBindings(mlir::func::FuncOp func,
                           const BufferLivenessAnalysis &bufferLiveness) {
  llvm::SmallVector<BufferBinding> bindings;
  llvm::DenseMap<mlir::Value, mlir::Value> joined;
  auto representative = [&](mlir::Value value) -> mlir::Value {
    if (value.getDefiningOp<mlir::memref::AllocOp>() &&
        canBindSingleSlot(bufferLiveness, value))
      return value;
    return joined.lookup(value);
  };

  // A join of two private branch outputs can share a base. Never derive
  // this from a common downstream user of two pre-existing values.
  func.walk([&](mlir::Operation *op) {
    if (auto branch = llvm::dyn_cast<mlir::scf::IfOp>(op)) {
      if (!branch.getNumResults())
        return;

      for (auto [result, a, b] :
           llvm::zip(branch.getResults(), branch.thenYield().getOperands(),
                     branch.elseYield().getOperands())) {
        mlir::Value left = representative(a), right = representative(b);
        if (!left || !right || left == right ||
            llvm::count(branch.thenYield().getOperands(), a) != 1 ||
            llvm::count(branch.elseYield().getOperands(), b) != 1)
          continue;

        auto exclusive = [&](mlir::Value v, mlir::Region &own) {
          if (branch->isAncestor(v.getDefiningOp()))
            return true;
          // A forwarded external input must not survive on the sibling path.
          if (!v.getDefiningOp<mlir::memref::AllocOp>())
            return false;
          if (v.getDefiningOp()->getParentOfType<mlir::LoopLikeOpInterface>() !=
              branch->getParentOfType<mlir::LoopLikeOpInterface>())
            return false;

          for (mlir::Operation *user : v.getUsers()) {
            if (user == own.front().getTerminator())
              continue;
            if (!isLocalAccess(user))
              return false;
            if (own.isAncestor(user->getParentRegion()))
              continue;
            if (!utils::isBeforeInMemoryView(user, branch))
              return false;
          }
          return true;
        };
        if ((!branch->isAncestor(a.getDefiningOp()) &&
             !branch->isAncestor(b.getDefiningOp())) ||
            !exclusive(a, branch.getThenRegion()) ||
            !exclusive(b, branch.getElseRegion()))
          continue;

        bindings.push_back(
            {left, right, op,
             llvm::cast<mlir::OpResult>(result).getResultNumber()});
        joined[result] = left;
      }
    }

    auto loop = llvm::dyn_cast<mlir::scf::ForOp>(op);
    if (!loop || executesAtMostOnce(loop))
      return;
    (void)forEachLoopCarriedValue(op, [&](LoopCarriedValue carried) {
      auto init = carried.init;
      auto source = representative(init);
      if (!source || !isPrivateLoopInit(init, op) ||
          llvm::count(loop.getInitArgs(), init) != 1 ||
          init.getType() != carried.yieldedValue.getType())
        return mlir::WalkResult::advance();
      for (mlir::Value root : bufferLiveness.getAliasAnalysis().getAllocations(
               carried.yieldedValue))
        if (loop->isAncestor(root.getDefiningOp()) &&
            canBindSingleSlot(bufferLiveness, root))
          bindings.push_back({source, root, op, carried.index});
      return mlir::WalkResult::advance();
    });
  });
  return bindings;
}

//===----------------------------------------------------------------------===//
// Optional same-event reuse
//===----------------------------------------------------------------------===//

// Conservatively exclude roots forwarded through control flow from ordinary
// same-event reuse. We do not prove overwrite safety on each path.
// Control-flow bindings and reuse across disjoint lifetimes are unaffected.
bool InplaceAnalysis::isEndpointCandidate(mlir::Value root) const {
  auto *info = bufferLiveness.getBufferInfo(root);
  return info && !info->isScratch && !info->isControlFlow &&
         !info->memoryUnique && !info->isPreloaded;
}

bool InplaceAnalysis::canShareRotation(mlir::Value src, mlir::Value dst,
                                       mlir::Operation *op) {
  auto slots = bufferLiveness.getNumSlots(src);
  if (slots != bufferLiveness.getNumSlots(dst))
    return false;
  return slots <= 1 || (src.getDefiningOp()->getBlock() == op->getBlock() &&
                        dst.getDefiningOp()->getBlock() == op->getBlock() &&
                        !wouldStallRotation(src, dst));
}

bool InplaceAnalysis::canReuseInput(const LivenessEvent &event,
                                    mlir::Value input, mlir::Value output,
                                    mlir::Value src, mlir::Value dst) {
  auto *op = event.operation;
  if (src == dst || !isEndpointCandidate(src) ||
      bufferLiveness.getBufferLifetime(src)->end != event.index ||
      bufferLiveness.getBufferInfo(src)->spanBits <
          bufferLiveness.getBufferInfo(dst)->spanBits ||
      !haveSameStaticLayout(input, output) ||
      !canOverwriteOperand(op, src, dst))
    return false;

  // Repeated identical operands are fine. Another view of either root
  // may still need the old data at the same instruction.
  for (mlir::Value value : op->getOperands()) {
    auto roots = bufferLiveness.getAliasAnalysis().getAllocations(value);
    if ((value != input && llvm::is_contained(roots, src)) ||
        (value != output && llvm::is_contained(roots, dst)))
      return false;
  }
  return canShareRotation(src, dst, op);
}

/// Allow same-event reuse only for a last read and a compatible first write.
/// A later read through any view extends the input lifetime. Another view
/// used by this op might still read the old data at the same event.
/// Multi-buffered operands must have compatible rotation phases.
/// Conservatively exclude the entire scratch root, even via another view.
/// Its address remains available after the workspace dies.
/// A direct traceback alone cannot exclude multiple or external origins.
static mlir::Value getInplaceAllocation(mlir::Value value,
                                        const BufferAliasAnalysis &aliases) {
  auto alloc = utils::tracebackMemRefToAlloc(value);
  auto roots = aliases.getAllocations(value);
  if (!alloc || roots.size() != 1 || roots.front() != alloc->getResult() ||
      aliases.mayAliasExternalBuffer(value))
    return {};
  return alloc->getResult();
}

mlir::LogicalResult InplaceAnalysis::collectInplaceCandidates(
    const BufferToSlotIndices &slotIndicesByBuffer,
    llvm::SmallVectorImpl<InplaceCandidate> &candidates) {
  return bufferLiveness.forEachEvent(
      [&](const LivenessEvent &event) -> mlir::LogicalResult {
        auto op = llvm::dyn_cast<mlir::hivm::HIVMStructuredOp>(event.operation);
        if (!op || op.getDpsInits().size() != 1)
          return mlir::success();

        mlir::Value output = op.getDpsInits().front();
        const auto &aliases = bufferLiveness.getAliasAnalysis();
        auto dst = getInplaceAllocation(output, aliases);
        if (!dst || llvm::is_contained(op.getDpsInputs(), output))
          return mlir::success();
        if (bufferLiveness.getFirstWrite(dst) != &event ||
            !isEndpointCandidate(dst) ||
            bufferLiveness.getBufferLifetime(dst)->begin != event.index)
          return mlir::success();

        llvm::DenseSet<mlir::Value> seen;
        for (mlir::Value input : op.getDpsInputs()) {
          if (!llvm::isa<mlir::MemRefType>(input.getType()))
            continue;
          auto src = getInplaceAllocation(input, aliases);
          if (!src)
            continue;
          if (!seen.insert(src).second)
            continue;
          if (!canReuseInput(event, input, output, src, dst))
            continue;
          auto from = slotIndicesByBuffer.find(src);
          auto to = slotIndicesByBuffer.find(dst);
          if (from == slotIndicesByBuffer.end() ||
              to == slotIndicesByBuffer.end() ||
              from->second.size() != bufferLiveness.getNumSlots(src) ||
              to->second.size() != bufferLiveness.getNumSlots(dst))
            return op->emitError("incomplete handoff rotation");
          for (auto [a, b] : llvm::zip_equal(from->second, to->second)) {
            if (a == b)
              return op->emitError("handoff requires distinct storage slots");
            candidates.push_back({a, b, event.index});
          }
        }
        return mlir::success();
      });
}

} // namespace mlir::hivm::greedy
