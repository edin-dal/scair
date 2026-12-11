// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = (memref<16x16xf16>, memref<?xf32, 3>, index, index, vector<4xf32>, vector<2x4xf16>, f32, f32) -> (), sym_name = "vector_ops"}> ({
  ^bb0(%arg0: memref<16x16xf16>, %arg1: memref<?xf32, 3>, %arg2: index, %arg3: index, %arg4: vector<4xf32>, %arg5: vector<2x4xf16>, %arg6: f32, %arg7: f32):
    %0 = "vector.load"(%arg0, %arg2, %arg3) : (memref<16x16xf16>, index, index) -> vector<8xf16>
    %1 = "vector.load"(%arg1, %arg2) <{alignment = 16 : i64}> : (memref<?xf32, 3>, index) -> vector<4xf32>
    %2 = "vector.load"(%arg1, %arg2) <{nontemporal = true}> : (memref<?xf32, 3>, index) -> vector<4xf32>
    "vector.store"(%arg4, %arg1, %arg2) : (vector<4xf32>, memref<?xf32, 3>, index) -> ()
    "vector.store"(%arg4, %arg1, %arg3) <{alignment = 8 : i64, nontemporal = true}> : (vector<4xf32>, memref<?xf32, 3>, index) -> ()
    %3 = "vector.extract"(%arg5) <{static_position = array<i64: 1, 2>}> : (vector<2x4xf16>) -> f16
    %4 = "vector.extract"(%arg5, %arg2) <{static_position = array<i64: -9223372036854775808>}> : (vector<2x4xf16>, index) -> vector<4xf16>
    %5 = "vector.extract"(%arg5, %arg3) <{static_position = array<i64: 1, -9223372036854775808>}> : (vector<2x4xf16>, index) -> f16
    %6 = "vector.bitcast"(%arg5) : (vector<2x4xf16>) -> vector<2x2xf32>
    %7 = "vector.bitcast"(%arg4) : (vector<4xf32>) -> vector<8xi16>
    %8 = "vector.from_elements"(%arg6, %arg7) : (f32, f32) -> vector<2xf32>
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @vector_ops(%0: memref<16x16xf16>, %1: memref<?xf32, 3 : i64>, %2: index, %3: index, %4: vector<4xf32>, %5: vector<2x4xf16>, %6: f32, %7: f32) {
// CHECK-NEXT:      %8 = "vector.load"(%0, %2, %3) : (memref<16x16xf16>, index, index) -> vector<8xf16>
// CHECK-NEXT:      %9 = "vector.load"(%1, %2) <{alignment = 16 : i64}> : (memref<?xf32, 3 : i64>, index) -> vector<4xf32>
// CHECK-NEXT:      %10 = "vector.load"(%1, %2) <{nontemporal = true}> : (memref<?xf32, 3 : i64>, index) -> vector<4xf32>
// CHECK-NEXT:      "vector.store"(%4, %1, %2) : (vector<4xf32>, memref<?xf32, 3 : i64>, index) -> ()
// CHECK-NEXT:      "vector.store"(%4, %1, %3) <{nontemporal = true, alignment = 8 : i64}> : (vector<4xf32>, memref<?xf32, 3 : i64>, index) -> ()
// CHECK-NEXT:      %11 = "vector.extract"(%5) <{static_position = array<i64: 1, 2>}> : (vector<2x4xf16>) -> f16
// CHECK-NEXT:      %12 = "vector.extract"(%5, %2) <{static_position = array<i64: -9223372036854775808>}> : (vector<2x4xf16>, index) -> vector<4xf16>
// CHECK-NEXT:      %13 = "vector.extract"(%5, %3) <{static_position = array<i64: 1, -9223372036854775808>}> : (vector<2x4xf16>, index) -> f16
// CHECK-NEXT:      %14 = vector.bitcast %5 : vector<2x4xf16> to vector<2x2xf32>
// CHECK-NEXT:      %15 = vector.bitcast %4 : vector<4xf32> to vector<8xi16>
// CHECK-NEXT:      %16 = "vector.from_elements"(%6, %7) : (f32, f32) -> vector<2xf32>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
