//===- greedy-boundary.mlir -----------------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory -split-input-file -verify-diagnostics | FileCheck %s --implicit-check-not=memref.alloc

// CHECK-LABEL: func.func @exact_fit
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK: %[[BUF:.*]] = hivm.hir.pointer_cast(%[[ZERO]])
// CHECK: hivm.hir.load {{.*}}outs(%[[BUF]]
// CHECK: hivm.hir.store ins(%[[BUF]]
module {
  func.func @exact_fit(%input: memref<98304xf16, #hivm.address_space<gm>>,
                        %output: memref<98304xf16, #hivm.address_space<gm>>) {
    %tmp = memref.alloc() : memref<98304xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%input : memref<98304xf16, #hivm.address_space<gm>>)
                  outs(%tmp : memref<98304xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%tmp : memref<98304xf16, #hivm.address_space<ub>>)
                   outs(%output : memref<98304xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// Exceed the 192 KiB limit by exactly 32 bytes.
module {
  // expected-error@+1 {{NoFitFound: UB entry 0 needs 196640 bytes, capacity 196608 bytes}}
  func.func @over_limit(%input: memref<98320xf16, #hivm.address_space<gm>>,
                        %output: memref<98320xf16, #hivm.address_space<gm>>) {
    %tmp = memref.alloc() : memref<98320xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%input : memref<98320xf16, #hivm.address_space<gm>>)
                  outs(%tmp : memref<98320xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%tmp : memref<98320xf16, #hivm.address_space<ub>>)
                   outs(%output : memref<98320xf16, #hivm.address_space<gm>>)
    return
  }
}
