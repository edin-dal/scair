// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic --allow-unregistered-dialect | scair-opt | filecheck %s

"test.op"() {space = #nvvm.memory_space<generic>} : () -> ()
"test.op"() {space = #nvvm.memory_space<global>} : () -> ()
"test.op"() {space = #nvvm.memory_space<shared>} : () -> ()
"test.op"() {space = #nvvm.memory_space<constant>} : () -> ()
"test.op"() {space = #nvvm.memory_space<local>} : () -> ()
"test.op"() {space = #nvvm.memory_space<tensor>} : () -> ()
"test.op"() {space = #nvvm.memory_space<shared_cluster>} : () -> ()

%0 = "test.op"() : () -> memref<4xf32, #nvvm.memory_space<global>>
%1 = "test.op"() : () -> memref<4xf32, #nvvm.memory_space<shared>>

// CHECK: "test.op"() {space = #nvvm.memory_space<generic>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<global>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<shared>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<constant>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<local>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<tensor>} : () -> ()
// CHECK: "test.op"() {space = #nvvm.memory_space<shared_cluster>} : () -> ()
// CHECK: %{{.*}} = "test.op"() : () -> memref<4xf32, #nvvm.memory_space<global>>
// CHECK: %{{.*}} = "test.op"() : () -> memref<4xf32, #nvvm.memory_space<shared>>

"test.op"() {kind = #nvvm<shfl_kind bfly>} : () -> ()
"test.op"() {kind = #nvvm.shfl_kind<idx>} : () -> ()
"test.op"() {layout = #nvvm.mma_layout<row>, type = #nvvm.mma_type<bf16>} : () -> ()
"test.op"() {layout = #nvvm.mma_layout<col>, type = #nvvm.mma_type<e2m1>} : () -> ()
"test.op"() {shape = #nvvm.shape<m = 16, n = 8, k = 16>} : () -> ()

// CHECK: "test.op"() {kind = #nvvm<shfl_kind bfly>} : () -> ()
// CHECK: "test.op"() {kind = #nvvm<shfl_kind idx>} : () -> ()
// CHECK: "test.op"() {layout = #nvvm.mma_layout<row>, type = #nvvm.mma_type<bf16>} : () -> ()
// CHECK: "test.op"() {layout = #nvvm.mma_layout<col>, type = #nvvm.mma_type<e2m1>} : () -> ()
// CHECK: "test.op"() {shape = #nvvm.shape<m = 16, n = 8, k = 16>} : () -> ()
