// RUN: scair-opt %s --verify-diagnostics | filecheck %s

%lhsi32, %rhsi32 = "test.op"() : () -> (i32, i32)
%ori = "arith.ori"(%lhsi32, %rhsi32) : (i32, i32) -> i1

// CHECK:       "builtin.module"() ({
// CHECK-NEXT:    %0, %1 = "test.op"() : () -> (i32, i32)
// CHECK-NEXT:    %2 = "arith.ori"(%0, %1) : (i32, i32) -> i1
// CHECK-NEXT:    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
// CHECK-NEXT:    > All parameters of TypeConstraint must be of the same type in operation arith.ori
// CHECK-NEXT:  }) : () -> ()
