//===- greedy-cbuf-nofit.mlir ---------------------------------------------===//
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

// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory 2>&1 | FileCheck %s
// CHECK: NoFitFound: L1 entry 1 needs 524288 bytes, capacity 524288 bytes, unshared_live_bytes=1048576
// CHECK-NOT: NoFitFound: UB

!m = memref<131072xi32, #hivm.address_space<cbuf>>
module {
  func.func @full(%z: index, %v: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %a = memref.alloc() : !m
    %b = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    memref.store %v, %b[%z] : !m
    %x = memref.load %a[%z] : !m
    %y = memref.load %b[%z] : !m
    %sum = arith.addi %x, %y : i32
    return %sum : i32
  }
}
