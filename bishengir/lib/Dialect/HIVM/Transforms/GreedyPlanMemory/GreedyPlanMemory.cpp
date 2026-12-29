//===- GreedyPlanMemory.cpp - Greedy local memory planning pass -----------===//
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
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir {
#define GEN_PASS_DEF_GREEDYPLANMEMORY
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

namespace mlir::hivm::greedy {

static void emitPlacementError(mlir::func::FuncOp func,
                               llvm::StringRef memorySpaceName,
                               llvm::Error error) {
  llvm::handleAllErrors(
      std::move(error),
      [&](const NoFitFound &miss) {
        func.emitError("NoFitFound: ")
            << memorySpaceName << " entry " << miss.index << " needs "
            << miss.sizeBytes << " bytes, capacity " << miss.capacityBytes
            << " bytes, unshared_live_bytes=" << miss.unsharedLiveBytes;
      },
      [&](const llvm::ErrorInfoBase &other) {
        func.emitError() << memorySpaceName
                         << " placement failed: " << other.message();
      });
}

mlir::FailureOr<PlacementResult>
computePlacement(mlir::func::FuncOp func, const PlacementRequest &request,
                 GreedyOptions options) {
  auto memorySpaceName = getLocalMemoryName(request.space);
  auto placement = GreedyStoragePlanner().plan(request.placementInput, options);
  if (!placement) {
    emitPlacementError(func, memorySpaceName, placement.takeError());
    return mlir::failure();
  }

  return std::move(*placement);
}

void reportPlacement(mlir::func::FuncOp func, const PlacementRequest &request,
                     const PlacementResult &placement, bool writebackPrepared) {
  auto diag = func.emitRemark();
  auto numRoots = request.slotIndicesByBuffer.size();
  // Keep the UB prefix and slot tuples readable by existing trace consumers.
  if (request.space == AddressSpace::UB)
    diag << "greedy-ub";
  else
    diag << "greedy-cube roots=" << numRoots
         << " domain=" << getLocalMemoryName(request.space);
  diag << " peak_bytes=" << placement.peakBytes
       << " capacity_bytes=" << request.placementInput.capacityBytes
       << " slots=" << placement.offsetsBytes.size();
  for (auto [i, offset] : llvm::enumerate(placement.offsetsBytes))
    diag << " [" << offset << "," << request.placementInput.slots[i].sizeBytes
         << "]";
  if (request.space == AddressSpace::UB)
    diag << " roots=" << numRoots;
  if (!writebackPrepared)
    diag << " status=writeback-rejected";
}

namespace {

struct GreedyPlanMemoryPass final
    : mlir::impl::GreedyPlanMemoryBase<GreedyPlanMemoryPass> {
  explicit GreedyPlanMemoryPass(const mlir::GreedyPlanMemoryOptions &opts)
      : GreedyPlanMemoryBase(opts) {}

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    auto ordering =
        llvm::StringSwitch<std::optional<SlotOrder>>(order.getValue())
            .Case("size", SlotOrder::Size)
            .Case("lifetime", SlotOrder::Lifetime)
            .Case("degree", SlotOrder::Degree)
            .Case("size-degree", SlotOrder::SizeAndDegree)
            .Default(std::nullopt);

    auto fit =
        llvm::StringSwitch<std::optional<FitPolicy>>(placement.getValue())
            .Case("first-fit", FitPolicy::FirstFit)
            .Case("best-fit", FitPolicy::BestFit)
            .Default(std::nullopt);

    if (!ordering || !fit) {
      module.emitError("invalid greedy order or placement");
      return signalPassFailure();
    }

    if (bankConstraints || mlir::hacc::utils::isRegBasedArch(module)) {
      module.emitError(
          "greedy does not support bank constraints or register-based targets");
      return signalPassFailure();
    }

    if (mlir::failed(planAndApplyLocalMemory(module, {*ordering, *fit})))
      return signalPassFailure();

    if (analysisOnly)
      markAllAnalysesPreserved();
  }

private:
  /// Keep Cube strategy and reporting independent of vector options.
  mlir::FailureOr<BufferToOffsets> planCube(mlir::func::FuncOp func) {
    return buildCubeWritebackPlan(func, cubeStrategy, report);
  }

  mlir::FailureOr<BufferToOffsets> planUB(mlir::func::FuncOp func,
                                          GreedyOptions options);
  mlir::LogicalResult planAndApplyLocalMemory(mlir::ModuleOp module,
                                              GreedyOptions options);
};

/// Build a UB layout without rewriting the function.
mlir::FailureOr<BufferToOffsets>
GreedyPlanMemoryPass::planUB(mlir::func::FuncOp func, GreedyOptions options) {
  auto request = buildUBPlacementRequest(func, disableInplace, traceStages);
  if (mlir::failed(request))
    return mlir::failure();

  auto placement = computePlacement(func, *request, options);
  if (mlir::failed(placement))
    return mlir::failure();

  auto writebackPlan = buildWritebackPlan(func, request->slotIndicesByBuffer,
                                          placement->offsetsBytes);
  if (report)
    reportPlacement(func, *request, *placement, mlir::succeeded(writebackPlan));
  return writebackPlan;
}

/// Skip an already lowered function. Mixing concrete local addresses with
/// new allocations would require reserving their occupied byte ranges.
static mlir::FailureOr<PlannerKind> classifyAllocations(mlir::func::FuncOp func,
                                                        bool cube) {
  bool hasLocalPointers = false;
  bool hasAllocations = false;
  auto walk = func.walk([&](mlir::Operation *op) {
    if (op->hasAttr(HIVMTightlyCoupledBufferAttr::name) ||
        op->hasAttr(MemPoolSizeAttr::name) ||
        op->hasAttr(MemPoolIdAttr::name) || llvm::isa<MmadL0Op, L12L0Op>(op)) {
      op->emitError("unsupported shared or explicit Cube allocation");
      return mlir::WalkResult::interrupt();
    }
    if (auto ptr = llvm::dyn_cast<PointerCastOp>(op))
      hasLocalPointers |= getOptionalHIVMAddressSpace(
                              ptr->getResult(0).getType()) != AddressSpace::GM;
    hasAllocations |= llvm::isa<mlir::memref::AllocOp>(op);
    return mlir::WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return mlir::failure();
  if (hasAllocations && hasLocalPointers)
    return func.emitError(
        "cannot mix existing local addresses and new allocations");
  if (!hasAllocations && (hasLocalPointers || cube))
    return PlannerKind::Unchanged;
  return cube ? PlannerKind::Cube : PlannerKind::Vector;
}

/// Select a planner or skip an already lowered function. Reject ambiguous
/// mixed kernels before dispatching to the corresponding address spaces.
static mlir::FailureOr<PlannerKind> classifyFunction(mlir::func::FuncOp func,
                                                     mlir::ModuleOp module) {
  auto core = queryFuncCoreType(func);
  bool cube = core == TFuncCoreType::AIC;
  bool mixed = isMixModule(module) || func->hasAttr(TPartOfMixAttr::name);
  if (core == TFuncCoreType::MIX ||
      (mixed && !cube && core != TFuncCoreType::AIV))
    return func.emitError("expected split AIC or AIV function");
  return classifyAllocations(func, cube);
}

/// Classify the entire module first, then compute all layouts. A planning
/// failure in the last function must leave earlier allocations untouched.
mlir::LogicalResult
GreedyPlanMemoryPass::planAndApplyLocalMemory(mlir::ModuleOp module,
                                              GreedyOptions options) {
  llvm::SmallVector<PendingPlan, 1> pending;
  for (auto func : module.getOps<mlir::func::FuncOp>()) {
    // VF bodies belong to the register-based 950 pipeline, outside the
    // current planner. Split AIV functions still require UB planning.
    if (func.isExternal() || mlir::hacc::utils::isHost(func) || isVF(func))
      continue;
    auto kind = classifyFunction(func, module);
    if (mlir::failed(kind))
      return mlir::failure();
    if (*kind == PlannerKind::Unchanged)
      continue;
    auto &task = pending.emplace_back();
    task.func = func;
    task.kind = *kind;
  }

  for (auto &task : pending) {
    auto func = task.func;
    auto result =
        task.kind == PlannerKind::Cube ? planCube(func) : planUB(func, options);
    if (mlir::failed(result))
      return mlir::failure();
    task.offsetsByBuffer = std::move(*result);
  }

  if (analysisOnly)
    return mlir::success();
  return applyPlans(pending);
}

} // namespace

mlir::LogicalResult applyPlans(llvm::MutableArrayRef<PendingPlan> pending) {
  for (auto &task : pending) {
    if (mlir::failed(applyPlan(task.func, task.offsetsByBuffer)))
      return mlir::failure();
    // The allocation values used as keys have been erased.
    task.offsetsByBuffer.clear();
  }
  return mlir::success();
}

} // namespace mlir::hivm::greedy

std::unique_ptr<mlir::Pass> mlir::hivm::createGreedyPlanMemoryPass(
    const mlir::GreedyPlanMemoryOptions &options) {
  return std::make_unique<greedy::GreedyPlanMemoryPass>(options);
}
