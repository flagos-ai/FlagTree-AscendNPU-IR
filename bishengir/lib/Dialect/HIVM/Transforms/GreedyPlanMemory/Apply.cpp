//===- Apply.cpp - Materialize local addresses ----------------------------===//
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
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/AllocToPointerCast.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::hivm::greedy {

namespace {

using MarkedPointers =
    llvm::MapVector<mlir::hivm::PointerCastOp,
                    llvm::SmallVector<mlir::annotation::MarkOp, 1>>;

// An empty target means that no enclosing loop requires hoisting.
mlir::FailureOr<mlir::Block *> getHoistBlock(mlir::Operation *op) {
  auto loop = op->getParentOfType<mlir::LoopLikeOpInterface>();
  if (!loop)
    return static_cast<mlir::Block *>(nullptr);
  if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(loop.getOperation()))
    return forOp.getBody();
  if (auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(loop.getOperation()))
    return whileOp.getAfter().isAncestor(op->getParentRegion())
               ? whileOp.getAfterBody()
               : whileOp.getBeforeBody();
  return op->emitError("unsupported loop for local memory planning");
}

// A static rotation is a property of the local allocation. Its declaration
// can follow the address through structured if/scope regions of the same
// iteration. No access or branch-dependent annotation operand may move.
bool canHoistBufferDeclaration(mlir::memref::AllocOp alloc,
                               mlir::annotation::MarkOp mark,
                               mlir::Block *target) {
  if (mark->getNumOperands() != 1 || mark->getBlock() != alloc->getBlock())
    return false;
  auto *block = alloc->getBlock();
  while (block != target) {
    auto *owner = block->getParentOp();
    if (!llvm::isa_and_nonnull<mlir::scf::IfOp, mlir::scope::ScopeOp>(owner))
      return false;
    block = owner->getBlock();
  }
  return true;
}

/// Check that every marked declaration can be moved before rewriting any IR.
mlir::LogicalResult validateHoistTargets(mlir::func::FuncOp func) {
  auto result = func.walk([](mlir::memref::AllocOp alloc) {
    // An inner serial loop does not make an enclosing parallel loop safe.
    for (auto *parent = alloc->getParentOp(); parent;
         parent = parent->getParentOp()) {
      if (llvm::isa<mlir::LoopLikeOpInterface>(parent) &&
          !llvm::isa<mlir::scf::ForOp, mlir::scf::WhileOp>(parent)) {
        alloc.emitError("unsupported loop for local memory planning");
        return mlir::WalkResult::interrupt();
      }
    }
    auto target = getHoistBlock(alloc);
    if (mlir::failed(target))
      return mlir::WalkResult::interrupt();
    if (!*target)
      return mlir::WalkResult::advance();
    for (auto *user : alloc->getUsers()) {
      auto mark = llvm::dyn_cast<mlir::annotation::MarkOp>(user);
      if (!mark || !mark->hasAttr(mlir::hivm::MultiBufferAttr::name))
        continue;
      if (!canHoistBufferDeclaration(alloc, mark, *target)) {
        mark.emitError("cannot hoist multi-buffer mark across a region "
                       "boundary or operand");
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return mlir::failure(result.wasInterrupted());
}

/// Move each pointer and its marks together to the chosen loop block.
mlir::LogicalResult hoistMarkedPointers(const MarkedPointers &pointers) {
  for (const auto &entry : pointers) {
    auto ptr = entry.first;
    auto target = getHoistBlock(ptr);
    if (mlir::failed(target))
      return mlir::failure();
    if (!*target)
      continue;
    if (&(*target)->front() != ptr.getOperation())
      ptr->moveBefore(&(*target)->front());
    mlir::Operation *last = ptr;
    for (auto mark : entry.second) {
      mark->moveAfter(last);
      last = mark;
    }
  }
  return mlir::success();
}

/// Check that substituting a dominating pointer preserves its full declaration.
bool haveSamePointerOperandsAndTypes(mlir::hivm::PointerCastOp a,
                                     mlir::hivm::PointerCastOp b) {
  return a->getAttrDictionary() == b->getAttrDictionary() &&
         llvm::equal(a->getResultTypes(), b->getResultTypes()) &&
         llvm::equal(a->getOperands(), b->getOperands());
}

/// Redirect only uses dominated by an equivalent pointer declaration.
void redirectDominatedUses(mlir::func::FuncOp func,
                           const MarkedPointers &pointers) {
  mlir::DominanceInfo dominance(func);
  llvm::SmallVector<mlir::hivm::PointerCastOp> candidates;
  func.walk<mlir::WalkOrder::PreOrder>([&](mlir::hivm::PointerCastOp ptr) {
    if (pointers.contains(ptr)) {
      candidates.push_back(ptr);
      return;
    }
    for (auto candidate : llvm::reverse(candidates)) {
      if (haveSamePointerOperandsAndTypes(ptr, candidate) &&
          dominance.dominates(candidate.getOperation(), ptr.getOperation())) {
        ptr->replaceAllUsesWith(candidate.getOperation());
        break;
      }
    }
  });
}

} // namespace

mlir::FailureOr<BufferToOffsets>
buildWritebackPlan(mlir::func::FuncOp func,
                   const BufferToSlotIndices &slotIndicesByBuffer,
                   llvm::ArrayRef<uint64_t> offsetsBytes) {
  if (mlir::failed(validateHoistTargets(func)))
    return mlir::failure();
  BufferToOffsets result;
  // Keep each allocation's phase order. Sorting offsets would change rotation.
  llvm::DenseSet<SlotIndex> covered;
  auto status = func.walk([&](mlir::memref::AllocOp alloc) {
    mlir::Value root = alloc.getResult();
    auto slots = slotIndicesByBuffer.find(root);
    if (slots == slotIndicesByBuffer.end() || slots->second.empty()) {
      alloc.emitError("missing local storage slot");
      return mlir::WalkResult::interrupt();
    }
    auto &offsets = result[root];
    llvm::DenseSet<SlotIndex> rotation;
    for (SlotIndex index : slots->second) {
      if (index >= offsetsBytes.size() || !rotation.insert(index).second) {
        alloc.emitError("invalid local storage slot index");
        return mlir::WalkResult::interrupt();
      }
      covered.insert(index);
      offsets.push_back(offsetsBytes[index]);
    }
    return mlir::WalkResult::advance();
  });
  if (status.wasInterrupted())
    return mlir::failure();
  if (result.size() != slotIndicesByBuffer.size() ||
      covered.size() != offsetsBytes.size())
    return func.emitError("incomplete local storage mapping");
  return result;
}

mlir::LogicalResult applyPlan(mlir::func::FuncOp func,
                              const BufferToOffsets &offsetsByBuffer) {
  if (mlir::failed(walkAllocToPointerCast(func, offsetsByBuffer)))
    return mlir::failure();
  MarkedPointers pointers;
  func.walk<mlir::WalkOrder::PreOrder>([&](mlir::annotation::MarkOp mark) {
    if (mark->hasAttr(mlir::hivm::MultiBufferAttr::name))
      if (auto ptr = mark.getSrc().getDefiningOp<mlir::hivm::PointerCastOp>())
        pointers[ptr].push_back(mark);
  });
  if (mlir::failed(hoistMarkedPointers(pointers)))
    return mlir::failure();
  redirectDominatedUses(func, pointers);
  return mlir::success();
}

} // namespace mlir::hivm::greedy
