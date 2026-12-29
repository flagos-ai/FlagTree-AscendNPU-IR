//===- LocalMemoryUtils.cpp - Decode HACC local memory parameters ---------===//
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

#include "LocalMemoryUtils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

namespace mlir::hivm::greedy {
bool MemorySpaceInfo::hasValidAllocationUnit() const {
  return llvm::isPowerOf2_64(allocationUnitBytes) &&
         capacityBytes >= allocationUnitBytes;
}

namespace {
using Spec = mlir::hacc::DeviceSpec;
using Target = mlir::hacc::HACCTargetDeviceSpecInterface;

/// Convert HACC bits to bytes. Zero signals a missing or invalid field to
/// readSpace(), which rejects the descriptor instead of assuming a capacity.
uint64_t readBytes(Target target, Spec key) {
  auto entry = target.getSpecForIdentifierEnum(key);
  if (!entry)
    return 0;
  auto bits = llvm::dyn_cast<mlir::IntegerAttr>(entry.getValue());
  if (!bits || !bits.getValue().isSignedIntN(64) || bits.getInt() <= 0 ||
      bits.getInt() % 8)
    return 0;
  return bits.getInt() / 8;
}

std::optional<MemorySpaceInfo> readSpace(Target target, AddressSpace space) {
  auto read = [&](Spec capacity,
                  Spec alignment) -> std::optional<MemorySpaceInfo> {
    MemorySpaceInfo memoryInfo{space, readBytes(target, capacity),
                               readBytes(target, alignment)};
    if (!memoryInfo.hasValidAllocationUnit())
      return std::nullopt;
    return memoryInfo;
  };
  switch (space) {
  case AddressSpace::UB:
    return read(Spec::UB_SIZE, Spec::UB_ALIGN_SIZE);
  case AddressSpace::L1:
    return read(Spec::L1_SIZE, Spec::L1_ALIGN_SIZE);
  case AddressSpace::L0C:
    return read(Spec::L0C_SIZE, Spec::L0C_ALIGN_SIZE);
  default:
    return std::nullopt;
  }
}
} // namespace

// The legacy UB fallback is a diagnostic label only. Never use it to select
// a capacity or an allocation unit.
llvm::StringRef getLocalMemoryName(AddressSpace space) {
  if (space == AddressSpace::L1)
    return "L1";
  if (space == AddressSpace::L0C)
    return "L0C";
  return "UB";
}

llvm::StringRef getLocalMemoryName(mlir::Value buffer) {
  auto space = getOptionalHIVMAddressSpace(buffer.getType());
  return space ? getLocalMemoryName(*space) : "UB";
}

mlir::FailureOr<MemorySpaceInfo> getMemorySpaceInfo(mlir::func::FuncOp func,
                                                    AddressSpace space) {
  auto target =
      mlir::hacc::utils::getNPUTargetSpec(utils::getTopLevelModuleOp(func));
  if (!target)
    return func.emitError() << "missing " << getLocalMemoryName(space)
                            << " device specification";
  auto memoryInfo = readSpace(*target, space);
  if (!memoryInfo)
    return func.emitError() << "expected byte-addressable "
                            << getLocalMemoryName(space) << " specifications";
  return *memoryInfo;
}

} // namespace mlir::hivm::greedy
