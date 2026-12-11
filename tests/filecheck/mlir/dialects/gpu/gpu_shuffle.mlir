// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = (f32, i64, vector<4xf16>, i32) -> (), sym_name = "shuffle"}> ({
  ^bb0(%arg0: f32, %arg1: i64, %arg2: vector<4xf16>, %arg3: i32):
    %0:2 = "gpu.shuffle"(%arg0, %arg3, %arg3) <{mode = #gpu<shuffle_mode xor>}> : (f32, i32, i32) -> (f32, i1)
    %1:2 = "gpu.shuffle"(%arg1, %arg3, %arg3) <{mode = #gpu<shuffle_mode up>}> : (i64, i32, i32) -> (i64, i1)
    %2:2 = "gpu.shuffle"(%arg2, %arg3, %arg3) <{mode = #gpu<shuffle_mode down>}> : (vector<4xf16>, i32, i32) -> (vector<4xf16>, i1)
    %3:2 = "gpu.shuffle"(%arg3, %arg3, %arg3) <{mode = #gpu<shuffle_mode idx>}> : (i32, i32, i32) -> (i32, i1)
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @shuffle(%0: f32, %1: i64, %2: vector<4xf16>, %3: i32) {
// CHECK-NEXT:      %4, %5 = "gpu.shuffle"(%0, %3, %3) <{mode = #gpu<shuffle_mode xor>}> : (f32, i32, i32) -> (f32, i1)
// CHECK-NEXT:      %6, %7 = "gpu.shuffle"(%1, %3, %3) <{mode = #gpu<shuffle_mode up>}> : (i64, i32, i32) -> (i64, i1)
// CHECK-NEXT:      %8, %9 = "gpu.shuffle"(%2, %3, %3) <{mode = #gpu<shuffle_mode down>}> : (vector<4xf16>, i32, i32) -> (vector<4xf16>, i1)
// CHECK-NEXT:      %10, %11 = "gpu.shuffle"(%3, %3, %3) <{mode = #gpu<shuffle_mode idx>}> : (i32, i32, i32) -> (i32, i1)
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
