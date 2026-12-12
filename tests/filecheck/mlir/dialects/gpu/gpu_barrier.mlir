// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "gpu.barrier"() : () -> ()
  "gpu.barrier"() {foo = 1 : i32} : () -> ()
  "gpu.barrier"() <{scope = #gpu.barrier_scope<subgroup>}> : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    "gpu.barrier"() <{scope = #gpu.barrier_scope<workgroup>}> : () -> ()
// CHECK-NEXT:    "gpu.barrier"() <{scope = #gpu.barrier_scope<workgroup>}> {foo = 1 : i32} : () -> ()
// CHECK-NEXT:    "gpu.barrier"() <{scope = #gpu.barrier_scope<subgroup>}> : () -> ()
// CHECK-NEXT:  }
