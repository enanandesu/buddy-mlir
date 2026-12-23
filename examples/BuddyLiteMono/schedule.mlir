//===- schedule.mlir - Lite-Mono FP32 CPU schedule   ---------------------===//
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

module attributes {transform.with_named_sequence} {
  transform.named_sequence @kernels(%root: !transform.any_op {transform.readonly}) {
    // Walk the rows of the right-hand matrix with unit stride.
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %product = transform.structured.generalize %mm
      : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %product iterator_interchange = [0, 2, 1]
      : (!transform.any_op) -> !transform.any_op

    // Reduce a block of eight input channels across the kernel before
    // advancing to the next block. Keep independent output channels adjacent.
    %conv = transform.structured.match ops{["linalg.conv_2d_nhwc_hwcf"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:4 = transform.structured.tile_using_for %conv
      tile_sizes [0, 4, 8, 32, 0, 0, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op,
          !transform.any_op, !transform.any_op, !transform.any_op)
    %generic = transform.structured.generalize %tiled
      : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %generic iterator_interchange = [0, 1, 2, 4, 5, 6, 3]
      : (!transform.any_op) -> !transform.any_op

    %depthwise = transform.structured.match ops{["linalg.depthwise_conv_2d_nhwc_hwcm"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %perChannel = transform.structured.generalize %depthwise
      : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %perChannel iterator_interchange = [0, 1, 2, 5, 6, 3, 4]
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }

  // Allow one rounding for a multiply-add without reassociating reductions.
  transform.named_sequence @contract(%root: !transform.any_op {transform.readonly}) {
    %ops = transform.structured.match ops{["arith.mulf", "arith.addf"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %contract = transform.param.constant #arith.fastmath<contract> -> !transform.any_param
    transform.annotate %ops "fastmath" = %contract : !transform.any_op, !transform.any_param
    transform.yield
  }
}
