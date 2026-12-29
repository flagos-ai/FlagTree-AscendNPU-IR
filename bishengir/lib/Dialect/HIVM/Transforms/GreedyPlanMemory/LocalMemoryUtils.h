//===- LocalMemoryUtils.h - Local memory device specifications ------------===//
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

#ifndef BISHENGIR_HIVM_GREEDY_LOCAL_MEMORY_UTILS_H
#define BISHENGIR_HIVM_GREEDY_LOCAL_MEMORY_UTILS_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace mlir::hivm::greedy {

/// Byte units for one address space. A slot may require stricter alignment.
struct MemorySpaceInfo {
  AddressSpace space;
  uint64_t capacityBytes;
  uint64_t allocationUnitBytes;

  bool hasValidAllocationUnit() const;
};

/// Read the capacity and allocation unit of one address space. Vector
/// kernels need only UB.
mlir::FailureOr<MemorySpaceInfo> getMemorySpaceInfo(mlir::func::FuncOp func,
                                                    AddressSpace space);

/// Use diagnostic names (L1, L0C, UB) instead of dialect mnemonics.
llvm::StringRef getLocalMemoryName(AddressSpace space);
llvm::StringRef getLocalMemoryName(mlir::Value buffer);

} // namespace mlir::hivm::greedy
#endif
