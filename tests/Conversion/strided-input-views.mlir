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

// A subview derives its result layout from the source type.
func.func @subview(%input: memref<8xf32, strided<[?], offset: ?>>)
    -> memref<4xf32, strided<[?], offset: ?>> {
  %view = memref.subview %input[0][4][2] : memref<8xf32, strided<[?], offset: ?>>
      to memref<4xf32, strided<[?], offset: ?>>
  return %view : memref<4xf32, strided<[?], offset: ?>>
}

// CHECK-LABEL: func.func @subview
// CHECK: memref.subview %arg0[0] [4] [2]

// A unit stride does not establish the zero offset of the allocation.
func.func @dynamic_offset(%input: memref<4xf32, strided<[1], offset: ?>>)
    -> memref<4xf32> {
  %copy = memref.alloc() : memref<4xf32>
  memref.copy %input, %copy : memref<4xf32, strided<[1], offset: ?>> to memref<4xf32>
  return %copy : memref<4xf32>
}

// CHECK-LABEL: func.func @dynamic_offset
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy %arg0, %[[COPY]]
// CHECK: return %[[COPY]]

// A symbolic affine map is not an input descriptor with a known layout.
func.func @affine_stride(%input: memref<4xf32, affine_map<(d0)[s0] -> (d0 * s0)>>) -> memref<4xf32> {
  %copy = memref.alloc() : memref<4xf32>
  memref.copy %input, %copy : memref<4xf32, affine_map<(d0)[s0] -> (d0 * s0)>> to memref<4xf32>
  return %copy : memref<4xf32>
}

// CHECK-LABEL: func.func @affine_stride
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy {{.*}}, %[[COPY]]
// CHECK: return %[[COPY]]

// The allocation can have its own offset and stride even for identical types.
func.func @strided_dest(%input: memref<4xf32, strided<[?], offset: ?>>,
                        %off: index, %step: index)
    -> memref<4xf32, strided<[?], offset: ?>> {
  %copy = memref.alloc()[%off, %step] : memref<4xf32, strided<[?], offset: ?>>
  memref.copy %input, %copy : memref<4xf32, strided<[?], offset: ?>> to memref<4xf32, strided<[?], offset: ?>>
  return %copy : memref<4xf32, strided<[?], offset: ?>>
}

// CHECK-LABEL: func.func @strided_dest
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy {{.*}}, %[[COPY]]
// CHECK: return %[[COPY]]

// A write to a subview of the input must not change the saved copy.
func.func @snapshot(%input: memref<4xf32>) -> memref<4xf32> {
  %copy = memref.alloc() : memref<4xf32>
  memref.copy %input, %copy : memref<4xf32> to memref<4xf32>
  %part = memref.subview %input[1][2][1] : memref<4xf32>
      to memref<2xf32, strided<[1], offset: 1>>
  %idx = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  memref.store %zero, %part[%idx] : memref<2xf32, strided<[1], offset: 1>>
  return %copy : memref<4xf32>
}

// CHECK-LABEL: func.func @snapshot
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy {{.*}}, %[[COPY]]
// CHECK: return %[[COPY]]
