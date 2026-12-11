// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = (i32, vector<4xi64>, f32, f32, vector<4xf64>) -> (), sym_name = "math"}> ({
  ^bb0(%arg0: i32, %arg1: vector<4xi64>, %arg2: f32, %arg3: f32, %arg4: vector<4xf64>):
    %0 = "llvm.urem"(%arg0, %arg0) : (i32, i32) -> i32
    %1 = "llvm.urem"(%arg1, %arg1) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %2 = "llvm.intr.exp"(%arg2) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32
    %3 = "llvm.intr.log"(%arg4) <{fastmathFlags = #llvm.fastmath<fast>}> : (vector<4xf64>) -> vector<4xf64>
    %4 = "llvm.intr.fabs"(%arg2) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32
    %5 = "llvm.intr.maxnum"(%arg2, %arg3) <{fastmathFlags = #llvm.fastmath<none>}> : (f32, f32) -> f32
    %6 = "llvm.intr.maxnum"(%arg4, %arg4) <{fastmathFlags = #llvm.fastmath<nnan>}> : (vector<4xf64>, vector<4xf64>) -> vector<4xf64>
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @math(%0: i32, %1: vector<4xi64>, %2: f32, %3: f32, %4: vector<4xf64>) {
// CHECK-NEXT:      %5 = "llvm.urem"(%0, %0) : (i32, i32) -> i32
// CHECK-NEXT:      %6 = "llvm.urem"(%1, %1) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
// CHECK-NEXT:      %7 = "llvm.intr.exp"(%2) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32
// CHECK-NEXT:      %8 = "llvm.intr.log"(%4) <{fastmathFlags = #llvm.fastmath<afn, arcp, contract, ninf, nnan, nsz, reassoc>}> : (vector<4xf64>) -> vector<4xf64>
// CHECK-NEXT:      %9 = "llvm.intr.fabs"(%2) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32
// CHECK-NEXT:      %10 = "llvm.intr.maxnum"(%2, %3) <{fastmathFlags = #llvm.fastmath<none>}> : (f32, f32) -> f32
// CHECK-NEXT:      %11 = "llvm.intr.maxnum"(%4, %4) <{fastmathFlags = #llvm.fastmath<nnan>}> : (vector<4xf64>, vector<4xf64>) -> vector<4xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
