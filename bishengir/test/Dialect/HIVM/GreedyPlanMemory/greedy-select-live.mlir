//===- greedy-select-live.mlir --------------------------------------------===//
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

// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="trace-stages report" -o /dev/null 2>&1 | FileCheck %s

// CHECK: UB12 life 0 2 8
// CHECK: UB12 life 1 3 8
// CHECK: NoFitFound

module {
  func.func @branch_view(%cond : i1, %in: memref<40960xf16, #hivm.address_space<gm>>,
                         %rhs: memref<40960xf16, #hivm.address_space<gm>>,
                         %out: memref<40960xf16, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<40960xf16, #hivm.address_space<ub>>
    %b = memref.alloc() : memref<40960xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<40960xf16, #hivm.address_space<gm>>)
                  outs(%a : memref<40960xf16, #hivm.address_space<ub>>)
    hivm.hir.load ins(%rhs : memref<40960xf16, #hivm.address_space<gm>>)
                  outs(%b : memref<40960xf16, #hivm.address_space<ub>>)
    %view = arith.select %cond, %a, %b : memref<40960xf16, #hivm.address_space<ub>>
    %tmp = memref.alloc() : memref<40960xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<40960xf16, #hivm.address_space<gm>>) outs(%tmp : memref<40960xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%tmp : memref<40960xf16, #hivm.address_space<ub>>) outs(%rhs : memref<40960xf16, #hivm.address_space<gm>>)
    hivm.hir.store ins(%view : memref<40960xf16, #hivm.address_space<ub>>)
                   outs(%out : memref<40960xf16, #hivm.address_space<gm>>)
    return
  }
}
