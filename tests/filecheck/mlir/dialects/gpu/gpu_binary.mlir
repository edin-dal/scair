// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "gpu.binary"() <{objects = [#gpu.object<#nvvm.target, "BLOB">], offloadingHandler = #gpu.select_object, sym_name = "kernels"}> : () -> ()
  "gpu.binary"() <{objects = [#gpu.object<#nvvm.target<chip = "sm_90">, properties = {O = 3 : i32}, assembly = "PTX">, #gpu.object<#nvvm.target, bin = "B">], offloadingHandler = #gpu.select_object<1 : i64>, sym_name = "k2"}> : () -> ()
  "gpu.binary"() <{objects = [#gpu.object<#nvvm.target, offload = "B">], offloadingHandler = #gpu.select_object<#nvvm.target>, sym_name = "k3"}> : () -> ()
  "gpu.binary"() <{objects = [#gpu.object<#nvvm.target, fatbin = "B">], offloadingHandler = #gpu.select_object, sym_name = "k4"}> : () -> ()
  "func.func"() <{function_type = (index, i32, memref<?xf32>, !gpu.async.token) -> (), sym_name = "f"}> ({
  ^bb0(%arg0: index, %arg1: i32, %arg2: memref<?xf32>, %arg3: !gpu.async.token):
    "gpu.launch_func"(%arg0, %arg0, %arg0, %arg0, %arg0, %arg0, %arg1, %arg2) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 0>}> : (index, index, index, index, index, index, i32, memref<?xf32>) -> ()
    "gpu.launch_func"(%arg1, %arg1, %arg1, %arg1, %arg1, %arg1, %arg1) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0>}> : (i32, i32, i32, i32, i32, i32, i32) -> ()
    %0 = "gpu.launch_func"(%arg3, %arg0, %arg0, %arg0, %arg0, %arg0, %arg0, %arg0, %arg0, %arg0, %arg2) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0>}> : (!gpu.async.token, index, index, index, index, index, index, index, index, index, memref<?xf32>) -> !gpu.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) {gpu.container_module} : () -> ()

// CHECK:       builtin.module attributes {gpu.container_module} {
// CHECK-NEXT:    "gpu.binary"() <{sym_name = "kernels", objects = [#gpu.object<#nvvm.target, "BLOB">], offloadingHandler = #gpu.select_object}> : () -> ()
// CHECK-NEXT:    "gpu.binary"() <{sym_name = "k2", objects = [#gpu.object<#nvvm.target<chip = "sm_90">, properties = {O = 3 : i32}, assembly = "PTX">, #gpu.object<#nvvm.target, bin = "B">], offloadingHandler = #gpu.select_object<1 : i64>}> : () -> ()
// CHECK-NEXT:    "gpu.binary"() <{sym_name = "k3", objects = [#gpu.object<#nvvm.target, offload = "B">], offloadingHandler = #gpu.select_object<#nvvm.target>}> : () -> ()
// CHECK-NEXT:    "gpu.binary"() <{sym_name = "k4", objects = [#gpu.object<#nvvm.target, "B">], offloadingHandler = #gpu.select_object}> : () -> ()
// CHECK-NEXT:    func.func @f(%0: index, %1: i32, %2: memref<?xf32>, %3: !gpu.async.token) {
// CHECK-NEXT:      "gpu.launch_func"(%0, %0, %0, %0, %0, %0, %1, %2) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 0>}> : (index, index, index, index, index, index, i32, memref<?xf32>) -> ()
// CHECK-NEXT:      "gpu.launch_func"(%1, %1, %1, %1, %1, %1, %1) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0>}> : (i32, i32, i32, i32, i32, i32, i32) -> ()
// CHECK-NEXT:      %4 = "gpu.launch_func"(%3, %0, %0, %0, %0, %0, %0, %0, %0, %0, %2) <{kernel = @kernels::@kernel, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0>}> : (!gpu.async.token, index, index, index, index, index, index, index, index, index, memref<?xf32>) -> !gpu.async.token
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:  }
