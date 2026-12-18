// mlir-opt's generic output is reprinted by scair-opt, which differs from mlir-opt
// only in how it names values and orders attributes.
// RUN: mlir-opt %s --split-input-file --arm-sme-vector-legalization --mlir-print-op-generic | scair-opt --split-input-file --print-generic | filecheck %s
// RUN: scair-opt %s --split-input-file -p arm-sme-vector-legalization --print-generic | filecheck %s

// Vectors spanning several SME tiles are split into one vector per tile.
// The input avoids what upstream's greedy preprocessing would also rewrite:
// dead operations, duplicate constants and constants inside nested regions.

// Upstream's `multi_tile_splat`.
"func.func"() <{function_type = () -> vector<[8]x[8]xi32>, sym_name = "multi_tile_splat"}> ({
  %0 = "arith.constant"() <{value = dense<42> : vector<[8]x[8]xi32>}> : () -> vector<[8]x[8]xi32>
  "func.return"(%0) : (vector<[8]x[8]xi32>) -> ()
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   function_type = () -> (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>)
// CHECK-NEXT:   %[[SPLAT:.*]] = "arith.constant"() <{value = dense<42> : vector<[4]x[4]xi32>}> : () -> vector<[4]x[4]xi32>
// CHECK-NEXT:   "func.return"(%[[SPLAT]], %[[SPLAT]], %[[SPLAT]], %[[SPLAT]]) : (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>) -> ()

// -----

// One tile per element width: 128 / width elements per slice.
"func.func"() <{function_type = () -> (vector<[32]x[16]xi8>, vector<[16]x[8]xi16>, vector<[4]x[2]xi64>), sym_name = "int_widths"}> ({
  %0 = "arith.constant"() <{value = dense<1> : vector<[32]x[16]xi8>}> : () -> vector<[32]x[16]xi8>
  %1 = "arith.constant"() <{value = dense<2> : vector<[16]x[8]xi16>}> : () -> vector<[16]x[8]xi16>
  %2 = "arith.constant"() <{value = dense<3> : vector<[4]x[2]xi64>}> : () -> vector<[4]x[2]xi64>
  "func.return"(%0, %1, %2) : (vector<[32]x[16]xi8>, vector<[16]x[8]xi16>, vector<[4]x[2]xi64>) -> ()
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   function_type = () -> (vector<[16]x[16]xi8>, vector<[16]x[16]xi8>, vector<[8]x[8]xi16>, vector<[8]x[8]xi16>, vector<[2]x[2]xi64>, vector<[2]x[2]xi64>)
// CHECK-NEXT:   %[[I8:.*]] = "arith.constant"() <{value = dense<1> : vector<[16]x[16]xi8>}> : () -> vector<[16]x[16]xi8>
// CHECK-NEXT:   %[[I16:.*]] = "arith.constant"() <{value = dense<2> : vector<[8]x[8]xi16>}> : () -> vector<[8]x[8]xi16>
// CHECK-NEXT:   %[[I64:.*]] = "arith.constant"() <{value = dense<3> : vector<[2]x[2]xi64>}> : () -> vector<[2]x[2]xi64>
// CHECK-NEXT:   "func.return"(%[[I8]], %[[I8]], %[[I16]], %[[I16]], %[[I64]], %[[I64]]) : (vector<[16]x[16]xi8>, vector<[16]x[16]xi8>, vector<[8]x[8]xi16>, vector<[8]x[8]xi16>, vector<[2]x[2]xi64>, vector<[2]x[2]xi64>) -> ()

// -----

"func.func"() <{function_type = () -> (vector<[8]x[16]xf16>, vector<[4]x[8]xf32>, vector<[2]x[4]xf64>), sym_name = "float_widths"}> ({
  %0 = "arith.constant"() <{value = dense<1.500000e+00> : vector<[8]x[16]xf16>}> : () -> vector<[8]x[16]xf16>
  %1 = "arith.constant"() <{value = dense<2.500000e+00> : vector<[4]x[8]xf32>}> : () -> vector<[4]x[8]xf32>
  %2 = "arith.constant"() <{value = dense<3.500000e+00> : vector<[2]x[4]xf64>}> : () -> vector<[2]x[4]xf64>
  "func.return"(%0, %1, %2) : (vector<[8]x[16]xf16>, vector<[4]x[8]xf32>, vector<[2]x[4]xf64>) -> ()
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   function_type = () -> (vector<[8]x[8]xf16>, vector<[8]x[8]xf16>, vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, vector<[2]x[2]xf64>, vector<[2]x[2]xf64>)
// CHECK-NEXT:   %[[F16:.*]] = "arith.constant"() <{value = dense<1.5> : vector<[8]x[8]xf16>}> : () -> vector<[8]x[8]xf16>
// CHECK-NEXT:   %[[F32:.*]] = "arith.constant"() <{value = dense<2.5> : vector<[4]x[4]xf32>}> : () -> vector<[4]x[4]xf32>
// CHECK-NEXT:   %[[F64:.*]] = "arith.constant"() <{value = dense<3.5> : vector<[2]x[2]xf64>}> : () -> vector<[2]x[2]xf64>
// CHECK-NEXT:   "func.return"(%[[F16]], %[[F16]], %[[F32]], %[[F32]], %[[F64]], %[[F64]]) : (vector<[8]x[8]xf16>, vector<[8]x[8]xf16>, vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, vector<[2]x[2]xf64>, vector<[2]x[2]xf64>) -> ()

// -----

// Signatures: an exact tile and other types stay, a multi-tile argument is split
// in place, in the function type and the entry block alike.
"func.func"() <{function_type = (vector<[4]x[4]xf32>, vector<[8]x[4]xf32>, i32) -> vector<[4]x[4]xf32>, sym_name = "signature"}> ({
^bb0(%arg0: vector<[4]x[4]xf32>, %arg1: vector<[8]x[4]xf32>, %arg2: i32):
  "func.return"(%arg0) : (vector<[4]x[4]xf32>) -> ()
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   function_type = (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32) -> vector<[4]x[4]xf32>
// CHECK-NEXT: ^bb0(%[[A:.*]]: vector<[4]x[4]xf32>, %[[B0:.*]]: vector<[4]x[4]xf32>, %[[B1:.*]]: vector<[4]x[4]xf32>, %[[C:.*]]: i32):
// CHECK-NEXT:   "func.return"(%[[A]]) : (vector<[4]x[4]xf32>) -> ()

// -----

// A declaration has a type and no body; its attributes are kept.
"func.func"() <{function_type = (vector<[8]x[4]xf32>) -> (), sym_name = "declaration", sym_visibility = "private"}> ({
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   function_type = (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-SAME:   sym_visibility = "private"
// CHECK-NEXT: }) : () -> ()

// -----

// Calls and returns: operands and results are flattened.
"func.func"() <{function_type = (vector<[8]x[4]xf32>, i32) -> (vector<[8]x[4]xf32>, i32), sym_name = "callee", sym_visibility = "private"}> ({
}) : () -> ()
"func.func"() <{function_type = (vector<[8]x[4]xf32>, i32) -> (vector<[8]x[4]xf32>, i32), sym_name = "caller"}> ({
^bb0(%arg0: vector<[8]x[4]xf32>, %arg1: i32):
  %0:2 = "func.call"(%arg0, %arg1) <{callee = @callee}> : (vector<[8]x[4]xf32>, i32) -> (vector<[8]x[4]xf32>, i32)
  "func.return"(%0#0, %0#1) : (vector<[8]x[4]xf32>, i32) -> ()
}) : () -> ()

// CHECK:      "func.func"()
// CHECK-SAME:   sym_name = "callee"
// CHECK-SAME:   function_type = (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32) -> (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32)
// CHECK:      "func.func"()
// CHECK-SAME:   sym_name = "caller"
// CHECK-NEXT: ^bb0(%[[A0:.*]]: vector<[4]x[4]xf32>, %[[A1:.*]]: vector<[4]x[4]xf32>, %[[N:.*]]: i32):
// CHECK-NEXT:   %[[R0:.*]], %[[R1:.*]], %[[R2:.*]] = "func.call"(%[[A0]], %[[A1]], %[[N]]) <{callee = @callee}> : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32) -> (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32)
// CHECK-NEXT:   "func.return"(%[[R0]], %[[R1]], %[[R2]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>, i32) -> ()

// -----

// scf.for: iter_args, block arguments and results are flattened.
"func.func"() <{function_type = (vector<[4]x[8]xf32>, index) -> vector<[4]x[8]xf32>, sym_name = "for_loop"}> ({
^bb0(%arg0: vector<[4]x[8]xf32>, %arg1: index):
  %0 = "arith.constant"() <{value = 0 : index}> : () -> index
  %1 = "arith.constant"() <{value = 1 : index}> : () -> index
  %2 = "scf.for"(%0, %arg1, %1, %arg0) ({
  ^bb0(%arg2: index, %arg3: vector<[4]x[8]xf32>):
    "scf.yield"(%arg3) : (vector<[4]x[8]xf32>) -> ()
  }) : (index, index, index, vector<[4]x[8]xf32>) -> vector<[4]x[8]xf32>
  "func.return"(%2) : (vector<[4]x[8]xf32>) -> ()
}) : () -> ()

// CHECK:      ^bb0(%[[ACC0:.*]]: vector<[4]x[4]xf32>, %[[ACC1:.*]]: vector<[4]x[4]xf32>, %[[UB:.*]]: index):
// CHECK-NEXT:   %[[LB:.*]] = "arith.constant"() <{value = 0 : index}> : () -> index
// CHECK-NEXT:   %[[STEP:.*]] = "arith.constant"() <{value = 1 : index}> : () -> index
// CHECK-NEXT:   %[[R0:.*]], %[[R1:.*]] = "scf.for"(%[[LB]], %[[UB]], %[[STEP]], %[[ACC0]], %[[ACC1]]) ({
// CHECK-NEXT:   ^bb{{[0-9]+}}(%[[I:.*]]: index, %[[IT0:.*]]: vector<[4]x[4]xf32>, %[[IT1:.*]]: vector<[4]x[4]xf32>):
// CHECK-NEXT:     "scf.yield"(%[[IT0]], %[[IT1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-NEXT:   }) : (index, index, index, vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>)
// CHECK-NEXT:   "func.return"(%[[R0]], %[[R1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()

// -----

// scf.if: both yields and the results are flattened; the splat is shared.
"func.func"() <{function_type = (i1, vector<[8]x[8]xi32>) -> vector<[8]x[8]xi32>, sym_name = "if_else"}> ({
^bb0(%arg0: i1, %arg1: vector<[8]x[8]xi32>):
  %0 = "arith.constant"() <{value = dense<7> : vector<[8]x[8]xi32>}> : () -> vector<[8]x[8]xi32>
  %1 = "scf.if"(%arg0) ({
    "scf.yield"(%arg1) : (vector<[8]x[8]xi32>) -> ()
  }, {
    "scf.yield"(%0) : (vector<[8]x[8]xi32>) -> ()
  }) : (i1) -> vector<[8]x[8]xi32>
  "func.return"(%1) : (vector<[8]x[8]xi32>) -> ()
}) : () -> ()

// CHECK:      ^bb0(%[[COND:.*]]: i1, %[[V0:.*]]: vector<[4]x[4]xi32>, %[[V1:.*]]: vector<[4]x[4]xi32>, %[[V2:.*]]: vector<[4]x[4]xi32>, %[[V3:.*]]: vector<[4]x[4]xi32>):
// CHECK-NEXT:   %[[SEVEN:.*]] = "arith.constant"() <{value = dense<7> : vector<[4]x[4]xi32>}> : () -> vector<[4]x[4]xi32>
// CHECK-NEXT:   %[[R0:.*]], %[[R1:.*]], %[[R2:.*]], %[[R3:.*]] = "scf.if"(%[[COND]]) ({
// CHECK-NEXT:     "scf.yield"(%[[V0]], %[[V1]], %[[V2]], %[[V3]]) : (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>) -> ()
// CHECK-NEXT:   }, {
// CHECK-NEXT:     "scf.yield"(%[[SEVEN]], %[[SEVEN]], %[[SEVEN]], %[[SEVEN]]) : (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>) -> ()
// CHECK-NEXT:   }) : (i1) -> (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>)
// CHECK-NEXT:   "func.return"(%[[R0]], %[[R1]], %[[R2]], %[[R3]]) : (vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>, vector<[4]x[4]xi32>) -> ()

// -----

// scf.while: inits, both regions' arguments, condition, yield and results.
"func.func"() <{function_type = (vector<[4]x[8]xf32>, i1) -> vector<[4]x[8]xf32>, sym_name = "while_loop"}> ({
^bb0(%arg0: vector<[4]x[8]xf32>, %arg1: i1):
  %0 = "scf.while"(%arg0) ({
  ^bb0(%arg2: vector<[4]x[8]xf32>):
    "scf.condition"(%arg1, %arg2) : (i1, vector<[4]x[8]xf32>) -> ()
  }, {
  ^bb0(%arg3: vector<[4]x[8]xf32>):
    "scf.yield"(%arg3) : (vector<[4]x[8]xf32>) -> ()
  }) : (vector<[4]x[8]xf32>) -> vector<[4]x[8]xf32>
  "func.return"(%0) : (vector<[4]x[8]xf32>) -> ()
}) : () -> ()

// CHECK:      ^bb0(%[[W0:.*]]: vector<[4]x[4]xf32>, %[[W1:.*]]: vector<[4]x[4]xf32>, %[[WC:.*]]: i1):
// CHECK-NEXT:   %[[R0:.*]], %[[R1:.*]] = "scf.while"(%[[W0]], %[[W1]]) ({
// CHECK-NEXT:   ^bb{{[0-9]+}}(%[[B0:.*]]: vector<[4]x[4]xf32>, %[[B1:.*]]: vector<[4]x[4]xf32>):
// CHECK-NEXT:     "scf.condition"(%[[WC]], %[[B0]], %[[B1]]) : (i1, vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-NEXT:   }, {
// CHECK-NEXT:   ^bb{{[0-9]+}}(%[[A0:.*]]: vector<[4]x[4]xf32>, %[[A1:.*]]: vector<[4]x[4]xf32>):
// CHECK-NEXT:     "scf.yield"(%[[A0]], %[[A1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-NEXT:   }) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>)
// CHECK-NEXT:   "func.return"(%[[R0]], %[[R1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()

// -----

// scf.index_switch: results and every region's yield.
"func.func"() <{function_type = (index, vector<[4]x[8]xf32>, vector<[4]x[8]xf32>) -> vector<[4]x[8]xf32>, sym_name = "index_switch"}> ({
^bb0(%arg0: index, %arg1: vector<[4]x[8]xf32>, %arg2: vector<[4]x[8]xf32>):
  %0 = "scf.index_switch"(%arg0) <{cases = array<i64: 1>}> ({
    "scf.yield"(%arg1) : (vector<[4]x[8]xf32>) -> ()
  }, {
    "scf.yield"(%arg2) : (vector<[4]x[8]xf32>) -> ()
  }) : (index) -> vector<[4]x[8]xf32>
  "func.return"(%0) : (vector<[4]x[8]xf32>) -> ()
}) : () -> ()

// CHECK:      ^bb0(%[[I:.*]]: index, %[[X0:.*]]: vector<[4]x[4]xf32>, %[[X1:.*]]: vector<[4]x[4]xf32>, %[[Y0:.*]]: vector<[4]x[4]xf32>, %[[Y1:.*]]: vector<[4]x[4]xf32>):
// CHECK-NEXT:   %[[S0:.*]], %[[S1:.*]] = "scf.index_switch"(%[[I]]) <{cases = array<i64: 1>}> ({
// CHECK-NEXT:     "scf.yield"(%[[X0]], %[[X1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-NEXT:   }, {
// CHECK-NEXT:     "scf.yield"(%[[Y0]], %[[Y1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()
// CHECK-NEXT:   }) : (index) -> (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>)
// CHECK-NEXT:   "func.return"(%[[S0]], %[[S1]]) : (vector<[4]x[4]xf32>, vector<[4]x[4]xf32>) -> ()

// -----

// An exact tile is left alone.
"func.func"() <{function_type = () -> vector<[4]x[4]xf32>, sym_name = "exact_tile"}> ({
  %0 = "arith.constant"() <{value = dense<1.000000e+00> : vector<[4]x[4]xf32>}> : () -> vector<[4]x[4]xf32>
  "func.return"(%0) : (vector<[4]x[4]xf32>) -> ()
}) : () -> ()

// CHECK:      function_type = () -> vector<[4]x[4]xf32>
// CHECK-NEXT:   %[[TILE:.*]] = "arith.constant"() <{value = dense<1.0> : vector<[4]x[4]xf32>}> : () -> vector<[4]x[4]xf32>
// CHECK-NEXT:   "func.return"(%[[TILE]]) : (vector<[4]x[4]xf32>) -> ()

// -----

// Not a multiple of a tile, not scalable, rank 1 and only partly scalable: left
// alone.
"func.func"() <{function_type = () -> (vector<[6]x[4]xf32>, vector<8x8xf32>, vector<[8]xf32>, vector<[8]x8xf32>), sym_name = "not_multiple"}> ({
  %0 = "arith.constant"() <{value = dense<1.000000e+00> : vector<[6]x[4]xf32>}> : () -> vector<[6]x[4]xf32>
  %1 = "arith.constant"() <{value = dense<2.000000e+00> : vector<8x8xf32>}> : () -> vector<8x8xf32>
  %2 = "arith.constant"() <{value = dense<3.000000e+00> : vector<[8]xf32>}> : () -> vector<[8]xf32>
  %3 = "arith.constant"() <{value = dense<4.000000e+00> : vector<[8]x8xf32>}> : () -> vector<[8]x8xf32>
  "func.return"(%0, %1, %2, %3) : (vector<[6]x[4]xf32>, vector<8x8xf32>, vector<[8]xf32>, vector<[8]x8xf32>) -> ()
}) : () -> ()

// CHECK:      function_type = () -> (vector<[6]x[4]xf32>, vector<8x8xf32>, vector<[8]xf32>, vector<[8]x8xf32>)
// CHECK-NEXT:   %[[C0:.*]] = "arith.constant"() <{value = dense<1.0> : vector<[6]x[4]xf32>}> : () -> vector<[6]x[4]xf32>
// CHECK-NEXT:   %[[C1:.*]] = "arith.constant"() <{value = dense<2.0> : vector<8x8xf32>}> : () -> vector<8x8xf32>
// CHECK-NEXT:   %[[C2:.*]] = "arith.constant"() <{value = dense<3.0> : vector<[8]xf32>}> : () -> vector<[8]xf32>
// CHECK-NEXT:   %[[C3:.*]] = "arith.constant"() <{value = dense<4.0> : vector<[8]x8xf32>}> : () -> vector<[8]x8xf32>
// CHECK-NEXT:   "func.return"(%[[C0]], %[[C1]], %[[C2]], %[[C3]]) : (vector<[6]x[4]xf32>, vector<8x8xf32>, vector<[8]xf32>, vector<[8]x8xf32>) -> ()
