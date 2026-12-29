//===- Cube.cpp - Independent L1 and L0C allocation ----------------------===//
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

namespace mlir::hivm::greedy {
mlir::FailureOr<BufferToOffsets>
buildCubeWritebackPlan(mlir::func::FuncOp func,
                       mlir::hivm::PlanMemoryStrategy strategy, bool report) {
  auto allocationCheck = func.walk([&](mlir::memref::AllocOp alloc) {
    auto type = alloc.getType();
    auto space = mlir::hivm::getOptionalHIVMAddressSpace(type);
    if ((space != mlir::hivm::AddressSpace::L1 &&
         space != mlir::hivm::AddressSpace::L0C) ||
        !type.hasStaticShape() || !type.getLayout().isIdentity() ||
        !type.getElementType().isIntOrFloat()) {
      alloc.emitError("unsupported local allocation for ")
          << func.getName() << ": " << type;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  if (allocationCheck.wasInterrupted())
    return mlir::failure();

  BufferLivenessAnalysis bufferLiveness(func);
  if (mlir::failed(analyzeAndVerifyBuffers(bufferLiveness)))
    return mlir::failure();

  // Preserve the existing First Fit policy. Input keeps each rotation next
  // to its primary slot. Sorting by size can fragment a feasible L1 layout,
  // so only an explicit largest-first strategy changes the order.
  auto order = strategy == PlanMemoryStrategy::LARGEST_FIRST ? SlotOrder::Size
                                                             : SlotOrder::Input;
  // Bind private branch outputs and proven loop states exactly once per
  // function. Ordinary operand overwrite remains a vector-only permission.
  auto bindings = collectControlFlowBindings(func, bufferLiveness);
  StorageSlotBuilder builder(bufferLiveness);
  BufferToSlotIndices slotIndicesByBuffer;
  llvm::SmallVector<uint64_t> offsetsBytes;

  // AIC has independent address spaces. Shift only the indices into the
  // combined writeback vector. L1 and L0C can both use offset zero.
  struct PlacementReport {
    PlacementRequest request;
    PlacementResult placement;
  };
  llvm::SmallVector<PlacementReport, 2> placementReports;
  for (auto space : {AddressSpace::L1, AddressSpace::L0C}) {
    auto memoryInfo = getMemorySpaceInfo(func, space);
    if (mlir::failed(memoryInfo))
      return mlir::failure();
    auto request = builder.buildPlacementRequest(bindings, *memoryInfo,
                                                 InplaceMode::Disabled);
    if (mlir::failed(request))
      return mlir::failure();
    auto placement =
        computePlacement(func, *request, {order, FitPolicy::FirstFit});
    if (mlir::failed(placement))
      return mlir::failure();
    for (const auto &item : request->slotIndicesByBuffer)
      for (auto index : item.second)
        slotIndicesByBuffer[item.first].push_back(offsetsBytes.size() + index);
    llvm::append_range(offsetsBytes, placement->offsetsBytes);
    if (report && !request->slotIndicesByBuffer.empty())
      placementReports.push_back({std::move(*request), std::move(*placement)});
  }

  auto writebackPlan =
      buildWritebackPlan(func, slotIndicesByBuffer, offsetsBytes);
  for (const auto &placementReport : placementReports)
    reportPlacement(func, placementReport.request, placementReport.placement,
                    mlir::succeeded(writebackPlan));
  return writebackPlan;
}

} // namespace mlir::hivm::greedy
