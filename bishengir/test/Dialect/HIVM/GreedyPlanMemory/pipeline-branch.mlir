//===- pipeline-branch.mlir -----------------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 \
// RUN:   -optimize-hivm-pipeline="target=Ascend910_9382 local-memory-planner=original" \
// RUN:   -mlir-print-ir-after=tensor-copy-insertion,hivm-plan-memory \
// RUN:   -o %t.original 2> %t.original.trace
// RUN: FileCheck %s --check-prefixes=CHECK,ORIGINAL < %t.original.trace
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 \
// RUN:   -optimize-hivm-pipeline="target=Ascend910_9382 local-memory-planner=greedy" \
// RUN:   -mlir-print-ir-after=tensor-copy-insertion,hivm-greedy-plan-memory \
// RUN:   -o %t.greedy 2> %t.greedy.trace
// RUN: FileCheck %s --check-prefixes=CHECK,GREEDY < %t.greedy.trace

// Both loads run before the branch. Only the else arm may overwrite A.
// CHECK-LABEL: IR Dump After TensorCopyInsertion
// CHECK: %[[BVAL:[a-zA-Z0-9_]+]] = hivm.hir.load ins(%arg1
// CHECK: scf.if
// CHECK: } else {
// CHECK: %[[SNAP:.*]] = bufferization.alloc_tensor() copy(%[[BVAL]])
// CHECK: scf.yield %[[SNAP]] : tensor

// ORIGINAL-LABEL: IR Dump After PlanMemory (hivm-plan-memory)
// GREEDY-LABEL: IR Dump After GreedyPlanMemory (hivm-greedy-plan-memory)
// ORIGINAL-DAG: %[[INIT:.*]] = arith.constant 256 : i64
// ORIGINAL-DAG: %[[TMP:.*]] = arith.constant 0 : i64
// GREEDY-DAG: %[[INIT:.*]] = arith.constant 0 : i64
// GREEDY-DAG: %[[TMP:.*]] = arith.constant 256 : i64
// ORIGINAL-DAG: %[[STORE:.*]] = arith.constant 512 : i64
// CHECK: %[[A:.*]] = hivm.hir.pointer_cast(%[[INIT]])
// CHECK: hivm.hir.load ins(%arg0 : {{.*}}outs(%[[A]] :
// CHECK: %[[B:.*]] = hivm.hir.pointer_cast(%[[TMP]])
// CHECK: hivm.hir.load ins(%arg1 : {{.*}}outs(%[[B]] :
// CHECK: %[[R:.*]] = scf.if
// CHECK: scf.yield %[[A]] : memref
// CHECK: } else {
// CHECK: %[[DEST:.*]] = hivm.hir.pointer_cast(%[[INIT]])
// CHECK: hivm.hir.copy ins(%[[B]] : {{.*}}outs(%[[DEST]] :
// CHECK: scf.yield %[[DEST]] : memref
// PR0 stages the store through a copy. Greedy can reuse the dead second input.
// ORIGINAL: %[[STAGED:.*]] = hivm.hir.pointer_cast(%[[STORE]])
// GREEDY: %[[STAGED:.*]] = hivm.hir.pointer_cast(%[[TMP]])
// CHECK: hivm.hir.copy ins(%[[R]] : {{.*}}outs(%[[STAGED]] : {{.*}}unaligned_scalar_copy
// CHECK: hivm.hir.store ins(%[[STAGED]] :

func.func @branch_copy(
    %src: tensor<64xf32>, %other: tensor<64xf32>,
    %dst: memref<64xf32>, %cond: i1)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %a = tensor.empty() : tensor<64xf32>
  %init = hivm.hir.load ins(%src : tensor<64xf32>) outs(%a : tensor<64xf32>) -> tensor<64xf32>
  %b = tensor.empty() : tensor<64xf32>
  %tmp = hivm.hir.load ins(%other : tensor<64xf32>) outs(%b : tensor<64xf32>) -> tensor<64xf32>
  %res = scf.if %cond -> (tensor<64xf32>) {
    scf.yield %init : tensor<64xf32>
  } else {
    scf.yield %tmp : tensor<64xf32>
  }
  hivm.hir.store ins(%res : tensor<64xf32>) outs(%dst : memref<64xf32>)
  return
}
