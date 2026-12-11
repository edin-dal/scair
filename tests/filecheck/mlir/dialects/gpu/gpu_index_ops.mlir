// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = () -> (), sym_name = "thread_id"}> ({
    %0 = "gpu.thread_id"() <{dimension = #gpu<dim x>}> : () -> index
    %1 = "gpu.thread_id"() <{dimension = #gpu<dim y>, upper_bound = 128 : index}> : () -> index
    %2 = "gpu.thread_id"() <{dimension = #gpu<dim z>}> : () -> index
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @thread_id() {
// CHECK-NEXT:      %0 = "gpu.thread_id"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:      %1 = "gpu.thread_id"() <{dimension = #gpu<dim y>, upper_bound = 128 : index}> : () -> index
// CHECK-NEXT:      %2 = "gpu.thread_id"() <{dimension = #gpu<dim z>}> : () -> index
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
