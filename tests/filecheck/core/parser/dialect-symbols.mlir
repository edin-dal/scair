// RUN: scair-opt %s | scair-opt | filecheck %s

#test = #test<rounding_mode upward>
!llvm = !llvm<ptr<3>>

// CHECK:   "test.op"() {mode = #test<rounding_mode upward>} : () -> ()
"test.op"() {mode = #test} : () -> ()
// CHECK:   %0 = "test.op"() : () -> !llvm.ptr<3>
%0 = "test.op"() : () -> !llvm
// CHECK:   %1 = "test.op"() : () -> !gpu.async.token
%1 = "test.op"() : () -> !gpu<async.token>
