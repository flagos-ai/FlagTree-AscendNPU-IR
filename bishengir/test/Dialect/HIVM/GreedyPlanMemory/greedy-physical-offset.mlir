//===- greedy-physical-offset.mlir ----------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory=report -o /dev/null 2>&1 | FileCheck %s
// CHECK: peak_bytes=192 capacity_bytes=196608 slots=2 [0,96] [96,96]
module {
  func.func @test(%srca: memref<2x16xf16, #hivm.address_space<gm>>, %srcb: memref<2x16xf16, #hivm.address_space<gm>>, %dsta: memref<2x16xf16, #hivm.address_space<gm>>, %dstb: memref<2x16xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned} {
    %a = memref.alloc() : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>
    hivm.hir.load ins(%srca : memref<2x16xf16, #hivm.address_space<gm>>) outs(%a : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>)
    %b = memref.alloc() : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>
    hivm.hir.load ins(%srcb : memref<2x16xf16, #hivm.address_space<gm>>) outs(%b : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>) outs(%dsta : memref<2x16xf16, #hivm.address_space<gm>>)
    hivm.hir.store ins(%b : memref<2x16xf16, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>) outs(%dstb : memref<2x16xf16, #hivm.address_space<gm>>)
    return
  }
}
