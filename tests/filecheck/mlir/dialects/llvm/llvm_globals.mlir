// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

"builtin.module"() ({
  "llvm.mlir.global"() <{addr_space = 0 : i32, constant, global_type = i32, linkage = #llvm.linkage<internal>, sym_name = "cst", unnamed_addr = 0 : i64, value = 42 : i32, visibility_ = 0 : i64}> ({
  }) : () -> ()
  "llvm.mlir.global"() <{addr_space = 0 : i32, global_type = f32, linkage = #llvm.linkage<external>, sym_name = "ext", unnamed_addr = 0 : i64, visibility_ = 0 : i64}> ({
  }) : () -> ()
  "llvm.mlir.global"() <{addr_space = 0 : i32, alignment = 1 : i64, constant, global_type = !llvm.array<6 x i8>, linkage = #llvm.linkage<private>, section = ".rodata", sym_name = "str", unnamed_addr = 2 : i64, value = "hello\00", visibility_ = 0 : i64}> ({
  }) : () -> ()
  "llvm.mlir.global"() <{addr_space = 0 : i32, global_type = i64, linkage = #llvm.linkage<internal>, sym_name = "tls", thread_local_, unnamed_addr = 0 : i64, visibility_ = 0 : i64}> ({
  }) : () -> ()
  "llvm.mlir.global"() <{addr_space = 0 : i32, global_type = i32, linkage = #llvm.linkage<linkonce>, sym_name = "init", unnamed_addr = 0 : i64, visibility_ = 0 : i64}> ({
    %2 = "llvm.mlir.constant"() <{value = 7 : i32}> : () -> i32
    "llvm.return"(%2) : (i32) -> ()
  }) : () -> ()
  "llvm.func"() <{CConv = #llvm.cconv<ccc>, function_type = !llvm.func<ptr ()>, linkage = #llvm.linkage<external>, sym_name = "use", unnamed_addr = 0 : i64, visibility_ = 0 : i64}> ({
    %0 = "llvm.mlir.addressof"() <{global_name = @cst}> : () -> !llvm.ptr
    %1 = "llvm.mlir.addressof"() <{global_name = @str}> : () -> !llvm.ptr
    "llvm.return"(%0) : (!llvm.ptr) -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    "llvm.mlir.global"() <{constant, linkage = #llvm.linkage<internal>, sym_name = "cst", unnamed_addr = 0 : i64, visibility_ = 0 : i64, addr_space = 0 : i32, value = 42 : i32, global_type = i32}> ({
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:    "llvm.mlir.global"() <{linkage = #llvm.linkage<external>, sym_name = "ext", unnamed_addr = 0 : i64, visibility_ = 0 : i64, addr_space = 0 : i32, global_type = f32}> ({
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:    "llvm.mlir.global"() <{constant, linkage = #llvm.linkage<private>, sym_name = "str", section = ".rodata", unnamed_addr = 2 : i64, visibility_ = 0 : i64, alignment = 1 : i64, addr_space = 0 : i32, value = "hello\00", global_type = !llvm.array<6 x i8>}> ({
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:    "llvm.mlir.global"() <{linkage = #llvm.linkage<internal>, sym_name = "tls", visibility_ = 0 : i64, addr_space = 0 : i32, global_type = i64, unnamed_addr = 0 : i64, thread_local_}> ({
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:    "llvm.mlir.global"() <{linkage = #llvm.linkage<linkonce>, sym_name = "init", unnamed_addr = 0 : i64, visibility_ = 0 : i64, addr_space = 0 : i32, global_type = i32}> ({
// CHECK-NEXT:      %0 = "llvm.mlir.constant"() <{value = 7 : i32}> : () -> i32
// CHECK-NEXT:      "llvm.return"(%0) : (i32) -> ()
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:    "llvm.func"() <{CConv = #llvm.cconv<ccc>, linkage = #llvm.linkage<external>, sym_name = "use", unnamed_addr = 0 : i64, visibility_ = 0 : i64, function_type = !llvm.func<!llvm.ptr ()>}> ({
// CHECK-NEXT:      %0 = "llvm.mlir.addressof"() <{global_name = @cst}> : () -> !llvm.ptr
// CHECK-NEXT:      %1 = "llvm.mlir.addressof"() <{global_name = @str}> : () -> !llvm.ptr
// CHECK-NEXT:      "llvm.return"(%0) : (!llvm.ptr) -> ()
// CHECK-NEXT:    }) : () -> ()
// CHECK-NEXT:  }
