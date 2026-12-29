//===- greedy-options.mlir ------------------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=size placement=first-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=size placement=best-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=lifetime placement=first-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=lifetime placement=best-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=degree placement=first-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=degree placement=best-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=size-degree placement=first-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="order=size-degree placement=best-fit" | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="analysis-only report" 2>&1 | FileCheck %s --check-prefix=DRY
// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="placement=bogus" 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory="bank-constraints" 2>&1 | FileCheck %s --check-prefix=BANK

// CHECK-LABEL: func.func @smoke
// CHECK-NOT: memref.alloc
// CHECK: hivm.hir.pointer_cast
// DRY: greedy-ub peak_bytes=256 capacity_bytes=196608 slots=1
// DRY: memref.alloc
// DRY-NOT: hivm.hir.pointer_cast
// BAD: invalid greedy order or placement
// BANK: greedy does not support bank constraints or register-based targets

module {
  func.func @smoke(%input: memref<128xf16, #hivm.address_space<gm>>,
                        %output: memref<128xf16, #hivm.address_space<gm>>) {
    %tmp = memref.alloc() : memref<128xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%input : memref<128xf16, #hivm.address_space<gm>>)
                  outs(%tmp : memref<128xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%tmp : memref<128xf16, #hivm.address_space<ub>>)
                   outs(%output : memref<128xf16, #hivm.address_space<gm>>)
    return
  }
}
