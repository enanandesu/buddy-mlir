//===- AssumeTightMemRefLayout.cpp ---------------------------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This file implements a helper pass that tightens memref arguments with a
// trailing dynamic stride to an explicitly unit-stride layout by reinterpreting
// the underlying buffer.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace {

/// Returns true if `type` is a memref whose layout uses a trailing dynamic
/// stride that we want to tighten to 1.
static bool hasLooseTrailingStride(MemRefType type) {
  if (!type.hasRank() || type.getRank() == 0)
    return false;
  auto layout = dyn_cast<StridedLayoutAttr>(type.getLayout());
  if (!layout)
    return false;
  ArrayRef<int64_t> strides = layout.getStrides();
  if (strides.empty())
    return false;
  int64_t trailingStride = strides.back();
  if (trailingStride == 1)
    return false;
  return ShapedType::isDynamic(trailingStride);
}

class AssumeTightMemRefLayoutPass
    : public PassWrapper<AssumeTightMemRefLayoutPass,
                         OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AssumeTightMemRefLayoutPass)

  StringRef getArgument() const final { return "assume-tight-memref-layout"; }

  StringRef getDescription() const final {
    return "Assume trailing unit stride for function arguments by tightening "
           "their layout with reinterpret_cast.";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.isExternal())
      return;

    // The unit-stride assumption is a calling convention. A view inside
    // the function can multiply the input stride, even when its result
    // type still has a dynamic trailing stride.
    for (BlockArgument value : func.getArguments()) {
      auto type = dyn_cast<MemRefType>(value.getType());
      if (!type || !hasLooseTrailingStride(type))
        continue;

      SmallVector<OpOperand *> toUpdate;
      for (OpOperand &use : value.getUses()) {
        Operation *owner = use.getOwner();
        // Metadata queries need the original strides. Views such as subview
        // also infer their result layout from the declared source layout.
        if (isa<func::ReturnOp, ViewLikeOpInterface>(owner))
          continue;
        if (isa<CallOpInterface>(owner))
          continue;
        if (isa<BranchOpInterface>(owner))
          continue;
        if (isa<RegionBranchOpInterface>(owner))
          continue;
        toUpdate.push_back(&use);
      }

      if (toUpdate.empty())
        continue;

      OpBuilder builder = OpBuilder::atBlockBegin(&func.front());

      // Extract the current layout metadata so we can rebuild a tighter view.
      auto metadata = memref::ExtractStridedMetadataOp::create(
          builder, value.getLoc(), value);

      SmallVector<OpFoldResult> sizes;
      sizes.reserve(type.getRank());
      auto metadataSizes = metadata.getSizes();
      for (auto [idx, dim] : llvm::enumerate(type.getShape())) {
        if (ShapedType::isDynamic(dim))
          sizes.push_back(metadataSizes[idx]);
        else
          sizes.push_back(builder.getIndexAttr(dim));
      }

      auto layout = cast<StridedLayoutAttr>(type.getLayout());
      ArrayRef<int64_t> strides = layout.getStrides();

      SmallVector<OpFoldResult> stridesOfr;
      stridesOfr.reserve(type.getRank());
      auto metadataStrides = metadata.getStrides();
      for (auto [idx, stride] : llvm::enumerate(strides)) {
        if (idx + 1 == strides.size()) {
          stridesOfr.push_back(builder.getIndexAttr(1));
          continue;
        }
        if (ShapedType::isDynamic(stride))
          stridesOfr.push_back(metadataStrides[idx]);
        else
          stridesOfr.push_back(builder.getIndexAttr(stride));
      }

      OpFoldResult offset;
      if (ShapedType::isDynamic(layout.getOffset()))
        offset = metadata.getOffset();
      else
        offset = builder.getIndexAttr(layout.getOffset());

      SmallVector<int64_t> tightenedStrides(strides.begin(), strides.end());
      tightenedStrides.back() = 1;
      auto tightenedLayout = StridedLayoutAttr::get(
          type.getContext(), layout.getOffset(), tightenedStrides);
      auto tightenedType =
          MemRefType::get(type.getShape(), type.getElementType(),
                          tightenedLayout, type.getMemorySpace());

      auto reinterpret = memref::ReinterpretCastOp::create(
          builder, value.getLoc(), tightenedType, metadata.getBaseBuffer(),
          offset, sizes, stridesOfr);

      for (OpOperand *operand : toUpdate)
        operand->set(reinterpret);
    }
  }
};

} // namespace

namespace mlir {
namespace buddy {

void registerAssumeTightMemRefLayoutPass() {
  PassRegistration<AssumeTightMemRefLayoutPass>();
}

} // namespace buddy
} // namespace mlir
