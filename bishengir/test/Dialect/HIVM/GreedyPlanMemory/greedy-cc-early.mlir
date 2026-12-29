//===- greedy-cc-early.mlir -----------------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 -hivm-greedy-plan-memory | FileCheck %s --implicit-check-not=memref.alloc
// RUN: not bishengir-opt %s -hivm-greedy-plan-memory 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: missing L1 device specification
// RUN: bishengir-opt %s -mlir-print-op-on-diagnostic=false -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="report" 2>&1 | FileCheck %s --implicit-check-not=memref.alloc
// RUN: bishengir-opt %s -mlir-print-op-on-diagnostic=false -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="report disable-inplace" 2>&1 | FileCheck %s --implicit-check-not=memref.alloc

// CHECK: scf.for
// CHECK: memref.load
// CHECK: memref.store
// CHECK: scf.yield

!m = memref<1xi32, #hivm.address_space<cc>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    %r = scf.for %i = %z to %two step %one iter_args(%prev = %a) -> (!m) {
      %n = memref.alloc() : !m
      %k = arith.index_cast %i : index to i32
      %old = memref.load %prev[%z] : !m
      memref.store %k, %n[%z] : !m
      memref.store %old, %dst[%i] : !g
      scf.yield %n : !m
    }
    return
  }
}
