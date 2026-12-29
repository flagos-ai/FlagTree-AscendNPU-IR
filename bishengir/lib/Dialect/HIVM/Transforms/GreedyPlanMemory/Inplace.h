//===- Inplace.h - In-place buffer reuse ----------------------------------===//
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

#ifndef BISHENGIR_HIVM_GREEDY_INPLACE_H
#define BISHENGIR_HIVM_GREEDY_INPLACE_H
#include "GreedyPlanMemory.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/InplaceReuseReachableMap.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/OptMemPlanForPipeline.h"

namespace mlir::hivm::greedy {

/// Borrow the analysis while the function is unchanged. Only optional
/// endpoint reuse consults DMA reachability. Loop safety is checked separately.
class InplaceAnalysis {
public:
  InplaceAnalysis(mlir::func::FuncOp func,
                  const BufferLivenessAnalysis &bufferLiveness)
      : bufferLiveness(bufferLiveness) {
    dmaFirstPipelineOpt.build(func, /*enableMmadL0Planning=*/false);
  }

  /// Append proven endpoint permissions for corresponding physical phases.
  mlir::LogicalResult
  collectInplaceCandidates(const BufferToSlotIndices &slotIndicesByBuffer,
                           llvm::SmallVectorImpl<InplaceCandidate> &candidates);

private:
  /// Check whole-root restrictions before considering an individual operand.
  bool isEndpointCandidate(mlir::Value root) const;

  /// Require matching phases and avoid a known DMA pipeline stall.
  bool canShareRotation(mlir::Value src, mlir::Value dst, mlir::Operation *op);

  /// Require an overwrite-safe last read and compatible rotation phases.
  bool canReuseInput(const LivenessEvent &event, mlir::Value input,
                     mlir::Value output, mlir::Value src, mlir::Value dst);

  /// Check a store from the output (MTE3) against the next input load (MTE2).
  bool wouldStallRotation(mlir::Value inputRoot, mlir::Value outputRoot);
  template <mlir::hivm::PIPE Pipe> bool isDmaReachable(mlir::Value allocValue);

  const BufferLivenessAnalysis &bufferLiveness;
  mlir::hivm::OptMemPlanForDma dmaFirstPipelineOpt;
  mlir::hivm::InplaceReuseReachableMap reachableMap;
};

} // namespace mlir::hivm::greedy
#endif
