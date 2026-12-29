//===- greedy-backedge-late-read.mlir -------------------------------------===//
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

// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory -o /dev/null 2>&1 | FileCheck %s
// CHECK: cannot prove UB loop read before overwrite

module {
  func.func @update_or_forward(
      %src0: memref<64xf32, #hivm.address_space<gm>>,
      %src1: memref<64xf32, #hivm.address_space<gm>>,
      %tmp_src: memref<64xf32, #hivm.address_space<gm>>,
      %dst: memref<64xf32, #hivm.address_space<gm>>,
      %cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init0 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src0 : memref<64xf32, #hivm.address_space<gm>>)
                  outs(%init0 : memref<64xf32, #hivm.address_space<ub>>)
    %saved = scf.if %cond -> (memref<64xf32, #hivm.address_space<ub>>) {
      scf.yield %init0 : memref<64xf32, #hivm.address_space<ub>>
    } else {
      scf.yield %init0 : memref<64xf32, #hivm.address_space<ub>>
    }
    %acc = scf.for %i = %c0 to %c2 step %c1 iter_args(%iter = %init0)
        -> (memref<64xf32, #hivm.address_space<ub>>) {
      %next = scf.if %cond -> (memref<64xf32, #hivm.address_space<ub>>) {
        %tmp = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.load ins(%tmp_src : memref<64xf32, #hivm.address_space<gm>>)
                      outs(%tmp : memref<64xf32, #hivm.address_space<ub>>)
        %out = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.vadd ins(%iter, %tmp : memref<64xf32, #hivm.address_space<ub>>,
                                        memref<64xf32, #hivm.address_space<ub>>)
                      outs(%out : memref<64xf32, #hivm.address_space<ub>>)
        scf.yield %out : memref<64xf32, #hivm.address_space<ub>>
      } else {
        scf.yield %iter : memref<64xf32, #hivm.address_space<ub>>
      }
      hivm.hir.store ins(%iter : memref<64xf32, #hivm.address_space<ub>>) outs(%dst : memref<64xf32, #hivm.address_space<gm>>)
      scf.yield %next : memref<64xf32, #hivm.address_space<ub>>
    }
    hivm.hir.store ins(%acc : memref<64xf32, #hivm.address_space<ub>>)
                   outs(%dst : memref<64xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%saved : memref<64xf32, #hivm.address_space<ub>>)
                   outs(%src1 : memref<64xf32, #hivm.address_space<gm>>)
    return
  }
}
