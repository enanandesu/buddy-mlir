// RUN: buddy-opt %s -eliminate-memref-copy -assume-tight-memref-layout | FileCheck %s

// A contiguous argument can have non-contiguous views. In particular, the
// stride of an even-channel slice is twice the input's last stride.
func.func @even_channels(%input: memref<8xf32, strided<[?], offset: ?>>,
                         %out: memref<4xf32>) -> memref<4xf32> {
  %base, %off, %size, %stride = memref.extract_strided_metadata %input
      : memref<8xf32, strided<[?], offset: ?>> -> memref<f32>, index, index, index
  %two = arith.constant 2 : index
  %step = arith.muli %stride, %two : index
  %even = memref.reinterpret_cast %base to offset: [%off], sizes: [4], strides: [%step]
      : memref<f32> to memref<4xf32, strided<[?], offset: ?>>
  %copy = memref.alloc() : memref<4xf32>
  memref.copy %even, %copy : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
  memref.copy %even, %out : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32>
  return %copy : memref<4xf32>
}

// CHECK-LABEL: func.func @even_channels
// CHECK: %[[STEP:.*]] = arith.muli
// CHECK: %[[EVEN:.*]] = memref.reinterpret_cast {{.*}} strides: [%[[STEP]]]
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy %[[EVEN]], %[[COPY]]
// CHECK: memref.copy %[[EVEN]], %arg1
// CHECK: return %[[COPY]]

// An explicitly non-unit argument stride must not be replaced with one.
func.func @stride_two(%input: memref<4xf32, strided<[2]>>) -> memref<4xf32> {
  %copy = memref.alloc() : memref<4xf32>
  memref.copy %input, %copy : memref<4xf32, strided<[2]>> to memref<4xf32>
  return %copy : memref<4xf32>
}

// CHECK-LABEL: func.func @stride_two
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy %arg0, %[[COPY]]
// CHECK: return %[[COPY]]
