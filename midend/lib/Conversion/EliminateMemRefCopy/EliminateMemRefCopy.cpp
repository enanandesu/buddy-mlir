//===- EliminateMemRefCopy.cpp - Eliminate redundant memref.copy ----------===//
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
// This pass eliminates redundant memref.copy operations that copy from function
// arguments to newly allocated memrefs. Instead, it replaces all uses of the
// allocated memref with the original argument, enabling in-place modifications.
//
// Pattern matched:
//   %alloc = memref.alloc() : memref<...>
//   memref.copy %arg, %alloc : memref<...> to memref<...>
//   // ... uses of %alloc ...
//
// Transformed to:
//   // ... uses of %arg (replacing %alloc) ...
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

static bool isFunctionArgument(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return false;
  return arg.getOwner()->isEntryBlock() &&
         isa<func::FuncOp>(arg.getOwner()->getParentOp());
}

static Value getFunctionArgumentRoot(Value value) {
  if (isFunctionArgument(value))
    return value;

  if (auto castOp = value.getDefiningOp<memref::CastOp>())
    return getFunctionArgumentRoot(castOp.getSource());

  if (auto reinterpretOp = value.getDefiningOp<memref::ReinterpretCastOp>())
    return getFunctionArgumentRoot(reinterpretOp.getSource());

  if (auto view = value.getDefiningOp<memref::SubViewOp>())
    return getFunctionArgumentRoot(view.getSource());

  if (auto result = dyn_cast<OpResult>(value)) {
    if (auto metadataOp =
            dyn_cast<memref::ExtractStridedMetadataOp>(result.getOwner()))
      return getFunctionArgumentRoot(metadataOp.getSource());
  }

  return {};
}

static bool isAliasOfFunctionArgument(Value value) {
  return static_cast<bool>(getFunctionArgumentRoot(value));
}

static bool areAllUsesDominatedBy(Value value, Operation *dominator,
                                  DominanceInfo &dominance) {
  for (OpOperand &use : value.getUses()) {
    if (!dominance.dominates(dominator, use.getOwner()))
      return false;
  }
  return true;
}

// Pattern to eliminate memref.copy from function arguments to allocations
struct EliminateMemRefCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    // Check if the source is a function argument
    Value source = copyOp.getSource();
    Value dest = copyOp.getTarget();

    // Check if the source is a function argument or an alias rooted at one.
    if (!isAliasOfFunctionArgument(source))
      return failure();

    // Replacing the snapshot allocation with the source argument is unsafe if
    // the original source is also modified elsewhere. In particular, a swap
    // lowers to two argument-to-allocation snapshots followed by copies back
    // to both arguments. Eliminating the snapshots makes the second copy read
    // the value written by the first one.
    Value sourceRoot = getFunctionArgumentRoot(source);
    func::FuncOp func = copyOp->getParentOfType<func::FuncOp>();
    bool sourceIsExternallyModified = false;
    func.walk([&](Operation *operation) {
      if (operation == copyOp.getOperation())
        return WalkResult::advance();

      if (auto otherCopy = dyn_cast<memref::CopyOp>(operation)) {
        if (getFunctionArgumentRoot(otherCopy.getTarget()) == sourceRoot) {
          sourceIsExternallyModified = true;
          return WalkResult::interrupt();
        }
      } else if (auto store = dyn_cast<memref::StoreOp>(operation)) {
        if (getFunctionArgumentRoot(store.getMemRef()) == sourceRoot) {
          sourceIsExternallyModified = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (sourceIsExternallyModified)
      return failure();

    // Check if destination is an allocation
    memref::AllocOp allocOp = dest.getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    // Verify that the types are compatible (same shape and element type)
    auto sourceType = dyn_cast<MemRefType>(source.getType());
    auto destType = dyn_cast<MemRefType>(dest.getType());
    if (!sourceType || !destType)
      return failure();

    // Check element types match
    if (sourceType.getElementType() != destType.getElementType())
      return failure();

    // Check shapes match (allowing for different layouts)
    if (sourceType.getShape() != destType.getShape())
      return failure();

    // Replacing an allocation must preserve its type. A copy can be what
    // gives a view a contiguous layout and a zero offset.
    if (!destType.getLayout().isIdentity())
      return failure();
    auto layout = dyn_cast<StridedLayoutAttr>(sourceType.getLayout());
    if (sourceType != destType) {
      // Only a direct argument with a dynamic inner stride can use the
      // input convention below. Cast compatibility alone is insufficient.
      if (source != sourceRoot || !layout || layout.getStrides().empty() ||
          !ShapedType::isDynamic(layout.getStrides().back()) ||
          !memref::CastOp::areCastCompatible(sourceType, destType))
        return failure();
    }

    // Collect all uses of the allocation. A few bufferization patterns create
    // a cast of the allocation before the copy and only use that cast after
    // the copy. Rebuild those casts from the replacement value so the copy can
    // still be eliminated without violating dominance.
    SmallVector<OpOperand *> dominatedUses;
    SmallVector<memref::CastOp> preCopyCasts;
    SmallVector<memref::DeallocOp> deallocs;
    DominanceInfo dominance(allocOp->getParentOp());
    for (OpOperand &use : allocOp->getUses()) {
      // Skip the copy operation itself
      if (use.getOwner() == copyOp.getOperation())
        continue;
      // The allocation will be removed, so its dealloc should be removed too.
      // Retargeting it to a function argument alias is invalid.
      if (auto deallocOp = dyn_cast<memref::DeallocOp>(use.getOwner())) {
        deallocs.push_back(deallocOp);
        continue;
      }

      if (dominance.dominates(copyOp.getOperation(), use.getOwner())) {
        dominatedUses.push_back(&use);
        continue;
      }

      auto castOp = dyn_cast<memref::CastOp>(use.getOwner());
      if (!castOp || use.getOperandNumber() != 0 ||
          !areAllUsesDominatedBy(castOp.getResult(), copyOp.getOperation(),
                                 dominance))
        return failure();

      preCopyCasts.push_back(castOp);
    }

    Value replacementValue = source;
    if (sourceType != destType) {
      Location loc = copyOp.getLoc();
      auto metadata =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, source);
      auto strides = metadata.getConstifiedMixedStrides();
      strides.back() = rewriter.getIndexAttr(1);

      SmallVector<int64_t> staticStrides(layout.getStrides());
      staticStrides.back() = 1;
      auto tightLayout = StridedLayoutAttr::get(
          rewriter.getContext(), layout.getOffset(), staticStrides);
      auto tightType =
          MemRefType::get(sourceType.getShape(), sourceType.getElementType(),
                          tightLayout, sourceType.getMemorySpace());
      auto view = memref::ReinterpretCastOp::create(
          rewriter, loc, tightType, metadata.getBaseBuffer(),
          metadata.getConstifiedMixedOffset(),
          metadata.getConstifiedMixedSizes(), strides);
      replacementValue = memref::CastOp::create(rewriter, loc, destType, view);
    }

    // Rebuild pre-copy casts at the copy position using the replacement value.
    rewriter.setInsertionPoint(copyOp);
    SmallVector<Operation *> aliasOpsToErase;
    for (memref::CastOp castOp : preCopyCasts) {
      Value aliasReplacement = replacementValue;
      Type aliasType = castOp.getResult().getType();
      if (aliasReplacement.getType() != aliasType)
        aliasReplacement = memref::CastOp::create(rewriter, castOp.getLoc(),
                                                  aliasType, aliasReplacement);
      castOp.getResult().replaceAllUsesWith(aliasReplacement);
      aliasOpsToErase.push_back(castOp.getOperation());
    }

    // Replace all uses of the allocation with the replacement value
    for (OpOperand *use : dominatedUses) {
      use->set(replacementValue);
    }

    // Erase the copy operation
    rewriter.eraseOp(copyOp);

    for (Operation *aliasOp : aliasOpsToErase) {
      if (aliasOp->use_empty())
        rewriter.eraseOp(aliasOp);
    }

    for (memref::DeallocOp deallocOp : deallocs)
      rewriter.eraseOp(deallocOp);

    // Erase the allocation if it has no more uses
    if (allocOp->use_empty()) {
      rewriter.eraseOp(allocOp);
    }

    return success();
  }
};

class EliminateMemRefCopyPass
    : public PassWrapper<EliminateMemRefCopyPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EliminateMemRefCopyPass)
  StringRef getArgument() const final { return "eliminate-memref-copy"; }
  StringRef getDescription() const final {
    return "Eliminate redundant memref.copy operations from function arguments "
           "to allocations.";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = func.getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<EliminateMemRefCopyPattern>(ctx);

    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::AnyOp);
    (void)applyPatternsGreedily(func, std::move(patterns), config);
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect>();
  }
};
} // namespace

namespace mlir {
namespace buddy {
void registerEliminateMemRefCopyPass() {
  PassRegistration<EliminateMemRefCopyPass>();
}
} // namespace buddy
} // namespace mlir
