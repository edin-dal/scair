// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

%i, %j = "test.op"() : () -> (index, index)
%vi, %vj = "test.op"() : () -> (vector<4xi32>, vector<4xi32>)
%vf, %vg = "test.op"() : () -> (vector<4xf32>, vector<4xf32>)
%ti = "test.op"() : () -> tensor<2x3xi64>
%tf = "test.op"() : () -> tensor<?xf16>

%andi = "arith.andi"(%i, %j) : (index, index) -> index
// CHECK:         %8 = "arith.andi"(%0, %1) : (index, index) -> index
%ori = "arith.ori"(%i, %j) : (index, index) -> index
// CHECK-NEXT:    %9 = "arith.ori"(%0, %1) : (index, index) -> index
%vandi = "arith.andi"(%vi, %vj) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
// CHECK-NEXT:    %10 = "arith.andi"(%2, %3) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
%vori = "arith.ori"(%vi, %vj) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
// CHECK-NEXT:    %11 = "arith.ori"(%2, %3) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
%vaddi = "arith.addi"(%vi, %vj) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
// CHECK-NEXT:    %12 = "arith.addi"(%2, %3) <{overflowFlags = #arith.overflow<none>}> : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
%tmuli = "arith.muli"(%ti, %ti) : (tensor<2x3xi64>, tensor<2x3xi64>) -> tensor<2x3xi64>
// CHECK-NEXT:    %13 = "arith.muli"(%6, %6) <{overflowFlags = #arith.overflow<none>}> : (tensor<2x3xi64>, tensor<2x3xi64>) -> tensor<2x3xi64>
%vmulf = "arith.mulf"(%vf, %vg) : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// CHECK-NEXT:    %14 = "arith.mulf"(%4, %5) <{fastmath = #arith.fastmath<none>}> : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
%tnegf = "arith.negf"(%tf) : (tensor<?xf16>) -> tensor<?xf16>
// CHECK-NEXT:    %15 = "arith.negf"(%7) <{fastmath = #arith.fastmath<none>}> : (tensor<?xf16>) -> tensor<?xf16>
%vcmpi = "arith.cmpi"(%vi, %vj) <{"predicate" = 2 : i64}> : (vector<4xi32>, vector<4xi32>) -> vector<4xi1>
// CHECK-NEXT:    %16 = "arith.cmpi"(%2, %3) <{predicate = 2 : i64}> : (vector<4xi32>, vector<4xi32>) -> vector<4xi1>
%vcmpf = "arith.cmpf"(%vf, %vg) <{"predicate" = 1 : i64}> : (vector<4xf32>, vector<4xf32>) -> vector<4xi1>
// CHECK-NEXT:    %17 = "arith.cmpf"(%4, %5) <{predicate = 1 : i64, fastmath = #arith.fastmath<none>}> : (vector<4xf32>, vector<4xf32>) -> vector<4xi1>
%vsitofp = "arith.sitofp"(%vi) : (vector<4xi32>) -> vector<4xf32>
// CHECK-NEXT:    %18 = "arith.sitofp"(%2) : (vector<4xi32>) -> vector<4xf32>
%vextf = "arith.extf"(%vf) : (vector<4xf32>) -> vector<4xf64>
// CHECK-NEXT:    %19 = "arith.extf"(%4) : (vector<4xf32>) -> vector<4xf64>
%vcast = "arith.index_cast"(%vi) : (vector<4xi32>) -> vector<4xindex>
// CHECK-NEXT:    %20 = "arith.index_cast"(%2) : (vector<4xi32>) -> vector<4xindex>
