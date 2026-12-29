//===- greedy-ub-slot-requests.mlir ---------------------------------------===//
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

// RUN: bishengir-opt %s -split-input-file -verify-diagnostics -hacc-append-device-spec=target=Ascend910_9382 -hivm-greedy-plan-memory -o /dev/null

!m = memref<1xi32, #hivm.address_space<ub>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m // expected-note {{first requested 2}}
    annotation.mark %a {hivm.multi_buffer = 3 : i32} : !m // expected-error {{conflicting UB slot requests: 3}}
    return
  }
}

// -----

!m = memref<1xi32, #hivm.address_space<ub>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    annotation.mark %a {hivm.multi_buffer = 3 : i32} : !m // expected-note {{first requested 3}}
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m // expected-error {{conflicting UB slot requests: 2}}
    return
  }
}

// -----

!m = memref<1xi32, #hivm.address_space<ub>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    annotation.mark %a {hivm.multi_buffer = 1 : i32} : !m // expected-note {{first requested 1}}
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m // expected-error {{conflicting UB slot requests: 2}}
    return
  }
}

// -----

!m = memref<1xi32, #hivm.address_space<ub>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m // expected-note {{first requested 2}}
    annotation.mark %a {hivm.multi_buffer = 1 : i32} : !m // expected-error {{conflicting UB slot requests: 1}}
    return
  }
}

// -----

!m = memref<1xi32, #hivm.address_space<ub>>
!g = memref<2xi32, #hivm.address_space<gm>>
module {
  func.func @probe(%dst: !g, %flag: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %v = arith.constant -1 : i32
    %a = memref.alloc() : !m
    memref.store %v, %a[%z] : !m
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !m
    return
  }
}
