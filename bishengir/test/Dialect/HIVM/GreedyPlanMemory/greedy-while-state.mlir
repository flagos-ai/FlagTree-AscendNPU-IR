//===- greedy-while-state.mlir --------------------------------------------===//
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

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory | FileCheck %s --implicit-check-not=memref.alloc
// CHECK-LABEL: func.func @while_state
// CHECK: %[[ACC:[^:]+]]:3 = scf.while (%[[A:[^ ]+]] = {{.*}}, %[[B:[^ ]+]] = {{.*}}, %[[K:[^ ]+]] =
// CHECK: scf.condition({{.*}}) %[[A]], %[[B]], %[[K]]
// CHECK: ^bb0(%[[X:[^:]+]]: {{.*}}, %[[Y:[^:]+]]: {{.*}}, %[[I:[^:]+]]: index):
// CHECK: %[[J:.*]] = arith.addi %[[I]],
// CHECK: %[[U:.*]] = hivm.hir.pointer_cast
// CHECK: hivm.hir.vadd ins(%[[X]], %[[Y]] {{.*}}outs(%[[U]]
// CHECK: scf.yield %[[U]], %[[Y]], %[[J]]
// CHECK: hivm.hir.store ins(%[[ACC]]#0
// CHECK: hivm.hir.store ins(%[[ACC]]#1

module {
  func.func @while_state(
      %src0: memref<64xf32, #hivm.address_space<gm>>,
      %src1: memref<64xf32, #hivm.address_space<gm>>,
      %tmp_src: memref<64xf32, #hivm.address_space<gm>>,
      %dst: memref<64xf32, #hivm.address_space<gm>>,
      %cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 3 : index
    %init0 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src0 : memref<64xf32, #hivm.address_space<gm>>)
                  outs(%init0 : memref<64xf32, #hivm.address_space<ub>>)
    %b = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src1 : memref<64xf32, #hivm.address_space<gm>>) outs(%b : memref<64xf32, #hivm.address_space<ub>>)
    %acc:3 = scf.while (%a = %init0, %z = %b, %k = %c0) : (memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>, index) -> (memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>, index) {
      %test = arith.cmpi ult, %k, %c2 : index
      scf.condition(%test) %a, %z, %k : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>, index
    } do {
    ^bb0(%x: memref<64xf32, #hivm.address_space<ub>>, %y: memref<64xf32, #hivm.address_space<ub>>, %i: index):
      %j = arith.addi %i, %c1 : index
      %u = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.vadd ins(%x, %y : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%u : memref<64xf32, #hivm.address_space<ub>>)
      scf.yield %u, %y, %j : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>, index
    }
    hivm.hir.store ins(%acc#0 : memref<64xf32, #hivm.address_space<ub>>) outs(%dst : memref<64xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%acc#1 : memref<64xf32, #hivm.address_space<ub>>) outs(%tmp_src : memref<64xf32, #hivm.address_space<gm>>)
    return
  }
}
