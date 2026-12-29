//===- pipeline-late.mlir -------------------------------------------------===//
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
// RUN:   -mlir-print-ir-after=insert-loop-init-copies,hivm-plan-memory \
// RUN:   -o %t.original 2> %t.original.trace
// RUN: FileCheck %s --check-prefixes=CHECK,ORIGINAL < %t.original.trace
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 \
// RUN:   -optimize-hivm-pipeline="target=Ascend910_9382 local-memory-planner=greedy" \
// RUN:   -mlir-print-ir-after=insert-loop-init-copies,hivm-greedy-plan-memory \
// RUN:   -o %t.greedy 2> %t.greedy.trace
// RUN: FileCheck %s --check-prefixes=CHECK,GREEDY < %t.greedy.trace

// The second store observes the original init even after two updates.
// CHECK-LABEL: IR Dump After InsertLoopInitCopies
// CHECK: %[[VAL:.*]] = hivm.hir.load ins(%arg0
// CHECK: %[[SNAP:.*]] = bufferization.alloc_tensor() copy(%[[VAL]])
// CHECK: scf.for {{.*}}iter_args({{.*}} = %[[SNAP]])
// CHECK: hivm.hir.store ins(%[[VAL]] : tensor

// ORIGINAL-LABEL: IR Dump After PlanMemory (hivm-plan-memory)
// GREEDY-LABEL: IR Dump After GreedyPlanMemory (hivm-greedy-plan-memory)
// CHECK-DAG: %[[INIT:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[TMP:.*]] = arith.constant 256 : i64
// CHECK-DAG: %[[WORK:.*]] = arith.constant 512 : i64
// ORIGINAL-DAG: %[[STORE:.*]] = arith.constant 768 : i64
// CHECK: %[[A:.*]] = hivm.hir.pointer_cast(%[[INIT]])
// CHECK: hivm.hir.load ins(%arg0 : {{.*}}outs(%[[A]] :
// CHECK: %[[B:.*]] = hivm.hir.pointer_cast(%[[TMP]])
// CHECK: hivm.hir.load ins(%arg1 : {{.*}}outs(%[[B]] :
// CHECK: %[[C:.*]] = hivm.hir.pointer_cast(%[[WORK]])
// CHECK: hivm.hir.copy ins(%[[A]] : {{.*}}outs(%[[C]] :
// CHECK: %[[R:.*]] = scf.for {{.*}}iter_args(%[[ITER:.*]] = %[[C]])
// CHECK: %[[OUT:.*]] = hivm.hir.pointer_cast(%[[WORK]])
// CHECK: hivm.hir.vadd ins(%[[ITER]], %[[B]] : {{.*}}outs(%[[OUT]] :
// CHECK: scf.yield %[[OUT]] : memref
// PR0 stages the store through a copy. Greedy can reuse the dead second input.
// ORIGINAL: %[[STAGED:.*]] = hivm.hir.pointer_cast(%[[STORE]])
// GREEDY: %[[STAGED:.*]] = hivm.hir.pointer_cast(%[[TMP]])
// CHECK: hivm.hir.copy ins(%[[R]] : {{.*}}outs(%[[STAGED]] : {{.*}}unaligned_scalar_copy
// CHECK: hivm.hir.store ins(%[[STAGED]] : {{.*}}outs(%arg2 :
// CHECK: hivm.hir.store ins(%[[A]] : {{.*}}outs(%arg3 :

func.func @read_init_after_loop(
    %src: tensor<64xf32>, %other: tensor<64xf32>,
    %dst: memref<64xf32>, %keep: memref<64xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %a = tensor.empty() : tensor<64xf32>
  %init = hivm.hir.load ins(%src : tensor<64xf32>) outs(%a : tensor<64xf32>) -> tensor<64xf32>
  %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%iter = %init) -> (tensor<64xf32>) {
    %b = tensor.empty() : tensor<64xf32>
    %tmp = hivm.hir.load ins(%other : tensor<64xf32>) outs(%b : tensor<64xf32>) -> tensor<64xf32>
    %c = tensor.empty() : tensor<64xf32>
    %out = hivm.hir.vadd ins(%iter, %tmp : tensor<64xf32>, tensor<64xf32>) outs(%c : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %out : tensor<64xf32>
  }
  hivm.hir.store ins(%res : tensor<64xf32>) outs(%dst : memref<64xf32>)
  hivm.hir.store ins(%init : tensor<64xf32>) outs(%keep : memref<64xf32>)
  return
}
