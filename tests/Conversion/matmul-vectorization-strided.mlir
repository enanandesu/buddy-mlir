// RUN: buddy-opt %s -matmul-vectorization | FileCheck %s
// RUN: buddy-opt %s -matmul-vectorization-decode | FileCheck %s

// A sliced RHS may have a dynamic stride even for slices with step one.
// Leave it to the general lowering when vector.load cannot prove unit stride.
func.func @sliced_rhs(%a: memref<1x8xf32>,
                      %b: memref<8x64xf32, strided<[?, ?], offset: ?>>,
                      %c: memref<1x64xf32>) {
  linalg.matmul ins(%a, %b : memref<1x8xf32>, memref<8x64xf32, strided<[?, ?], offset: ?>>)
                outs(%c : memref<1x64xf32>)
  return
}

// CHECK-LABEL: func.func @sliced_rhs
// CHECK: linalg.matmul

func.func @strided_output(%a: memref<1x8xf32>, %b: memref<8x64xf32>,
                          %c: memref<1x64xf32, strided<[128, 2]>>) {
  linalg.matmul ins(%a, %b : memref<1x8xf32>, memref<8x64xf32>)
                outs(%c : memref<1x64xf32, strided<[128, 2]>>)
  return
}

// CHECK-LABEL: func.func @strided_output
// CHECK: linalg.matmul

// Only the RHS and output use vector accesses.
func.func @strided_lhs(%a: memref<1x8xf32, strided<[16, 2]>>,
                       %b: memref<8x64xf32>, %c: memref<1x64xf32>) {
  linalg.matmul ins(%a, %b : memref<1x8xf32, strided<[16, 2]>>, memref<8x64xf32>)
                outs(%c : memref<1x64xf32>)
  return
}

// CHECK-LABEL: func.func @strided_lhs
// CHECK: vector.load %arg1
// CHECK: vector.store {{.*}}, %arg2

// Physical unit stride does not imply unit stride along the result columns.
func.func @transposed_rhs(%a: memref<1x8xf32>, %b: memref<64x8xf32>,
                          %c: memref<1x64xf32>) {
  linalg.matmul indexing_maps = [
    affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>,
    affine_map<(m, n, k) -> (m, n)>]
    ins(%a, %b : memref<1x8xf32>, memref<64x8xf32>)
    outs(%c : memref<1x64xf32>)
  return
}

// CHECK-LABEL: func.func @transposed_rhs
// CHECK: linalg.matmul
