//===- greedy-mix.mlir ----------------------------------------------------===//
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

// A valid non-default capacity must be read from the descriptor.
// RUN: sed 's/"L1_SIZE", 4194304/"L1_SIZE", 8388608/' %s | bishengir-opt -hivm-greedy-plan-memory="report" 2>&1 | FileCheck %s --check-prefix=SIZED
// SIZED: greedy-cube roots={{[0-9]+}} domain=L1 peak_bytes={{[0-9]+}} capacity_bytes=1048576
// RUN: sed 's/"L1_ALIGN_SIZE", 256/"L1_ALIGN_SIZE", 192/' %s | not bishengir-opt -hivm-greedy-plan-memory 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: expected byte-addressable L1 specifications
// RUN: bishengir-opt %s -hivm-greedy-plan-memory="report" 2>&1 | FileCheck %s
// RUN: bishengir-opt %s -hivm-greedy-plan-memory -hivm-greedy-plan-memory | FileCheck %s --check-prefix=TWICE
// TWICE: hivm.hir.pointer_cast
// TWICE: hivm.hir.vabs
// RUN: bishengir-opt %s -hivm-greedy-plan-memory="analysis-only" | FileCheck %s --check-prefix=PLAN --implicit-check-not=pointer_cast
// CHECK: greedy-cube roots=
// CHECK: greedy-ub peak_bytes=8192
// CHECK: func.func @fn_dot_mix_aic
// CHECK: hivm.hir.pointer_cast
// CHECK: sync_block_set
// CHECK: func.func @fn_dot_mix_aiv
// CHECK: sync_block_wait
// CHECK: hivm.hir.vabs
// PLAN-NOT: pointer_cast
// PLAN: memref.alloc()
// PLAN: func.func @fn_dot_mix_aiv
// PLAN: memref.alloc()
// PLAN-NOT: pointer_cast
#map = affine_map<()[s0] -> (s0 * 64)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hacc.hivmc_compatible_print = false, hacc.hivmc_version = #hacc.hivmc_version<"0.0.0">, hacc.target = #hacc.target<"Ascend910_9382">, hivm.module_core_type = #hivm.module_core_type<MIX>, memref.memref_as_ptr} {
  func.func @fn_dot_infer_workspace_shape_function() -> index attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<infer_workspace_shape_function>} {
    %c16384 = arith.constant 16384 : index
    return %c16384 : index
  }
  func.func @fn_dot_infer_task_type_function() -> i8 attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<infer_task_type_function>} {
    %c32_i8 = arith.constant 32 : i8
    return %c32_i8 : i8
  }
  func.func @fn_dot_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, false, false, false]> : vector<8xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix"} {
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %c0 = arith.constant 0 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg5, %arg6 : i32
    %1 = arith.muli %0, %arg7 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [128, 64], strides: [64, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<128x64xf32, #hivm.address_space<gm>>
    %alloc = memref.alloc() : memref<8x8x16x8xf32, #hivm.address_space<cbuf>>
    %cast = memref.cast %alloc : memref<8x8x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast : memref<128x64xf32, #hivm.address_space<gm>>) outs(%cast : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>)
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [64, 32], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<64x32xf32, #hivm.address_space<gm>>
    %alloc_1 = memref.alloc() : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
    %cast_2 = memref.cast %alloc_1 : memref<4x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_0 : memref<64x32xf32, #hivm.address_space<gm>>) outs(%cast_2 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>)
    %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<2x8x16x16xf32, #hivm.address_space<cc>>
    %cast_4 = memref.cast %alloc_3 : memref<2x8x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
    hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%cast, %cast_2, %true, %c128, %c64, %c32 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_4 : memref<?x?x?x?xf32, #hivm.address_space<cc>>)
    %2 = memref_ext.alloc_workspace() from %arg1 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<128x32xf32, #hivm.address_space<gm>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%alloc_3 : memref<2x8x16x16xf32, #hivm.address_space<cc>>) outs(%2 : memref<128x32xf32, #hivm.address_space<gm>>)
    annotation.mark %2 : memref<128x32xf32, #hivm.address_space<gm>>
    hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
    return
  }
  func.func @fn_dot_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, false, false, false]> : vector<8xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %0 = arith.muli %arg5, %arg6 : i32
    %1 = arith.muli %0, %arg7 : i32
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [128, 32], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<128x32xf32, #hivm.address_space<gm>>
    %2 = hivm.hir.get_sub_block_idx -> i64
    %3 = arith.index_cast %2 : i64 to index
    %4 = affine.apply #map()[%3]
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    annotation.mark %1 {logical_block_num} : i32
    %5 = memref_ext.alloc_workspace() from %arg1 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<128x32xf32, #hivm.address_space<gm>>
    %subview = memref.subview %5[%4, 0] [64, 32] [1, 1] : memref<128x32xf32, #hivm.address_space<gm>> to memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
    %collapse_shape = memref.collapse_shape %subview [[0, 1]] : memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> into memref<2048xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %alloc = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%collapse_shape : memref<2048xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%alloc : memref<2048xf32, #hivm.address_space<ub>>) {"hivm.inserted-load"} core_type = <VECTOR>
    %alloc_0 = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
    hivm.hir.vabs ins(%alloc : memref<2048xf32, #hivm.address_space<ub>>) outs(%alloc_0 : memref<2048xf32, #hivm.address_space<ub>>)
    %subview_1 = memref.subview %reinterpret_cast[%4, 0] [64, 32] [1, 1] {to_be_bubbled_slice = 0 : i64} : memref<128x32xf32, #hivm.address_space<gm>> to memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape_2 = memref.collapse_shape %subview_1 [[0, 1]] : memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> into memref<2048xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.store ins(%alloc_0 : memref<2048xf32, #hivm.address_space<ub>>) outs(%collapse_shape_2 : memref<2048xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) {tiled_op}
    return
  }
}
