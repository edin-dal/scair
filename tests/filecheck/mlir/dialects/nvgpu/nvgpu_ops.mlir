// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = (memref<128x128xf16, 3>, index, index) -> (), sym_name = "ldmatrix"}> ({
  ^bb0(%arg0: memref<128x128xf16, 3>, %arg1: index, %arg2: index):
    %0 = "nvgpu.ldmatrix"(%arg0, %arg1, %arg2) <{numTiles = 4 : i32, transpose = false}> : (memref<128x128xf16, 3>, index, index) -> vector<4x2xf16>
    %1 = "nvgpu.ldmatrix"(%arg0, %arg1, %arg2) <{numTiles = 1 : i32, transpose = true}> : (memref<128x128xf16, 3>, index, index) -> vector<1x2xf16>
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @ldmatrix(%0: memref<128x128xf16, 3 : i64>, %1: index, %2: index) {
// CHECK-NEXT:      %3 = "nvgpu.ldmatrix"(%0, %1, %2) <{transpose = false, numTiles = 4 : i32}> : (memref<128x128xf16, 3 : i64>, index, index) -> vector<4x2xf16>
// CHECK-NEXT:      %4 = "nvgpu.ldmatrix"(%0, %1, %2) <{transpose = true, numTiles = 1 : i32}> : (memref<128x128xf16, 3 : i64>, index, index) -> vector<1x2xf16>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
