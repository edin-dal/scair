// RUN: scair-opt %s | filecheck %s

%0 = "test.op"() {hello = "world", "quoted" = i3298} : () -> i32
"test.op"(%0) : (i32) -> ()
"test.op"() <{dict = {a = 1 : i32, unit}}> {nested = [{}, {b = {c}}]} : () -> ()

// CHECK: builtin.module {
// CHECK:   %0 = "test.op"() {hello = "world", quoted = i3298} : () -> i32
// CHECK:   "test.op"(%0) : (i32) -> ()
// CHECK:   "test.op"() <{dict = {a = 1 : i32, unit}}> {nested = [{}, {b = {c}}]} : () -> ()
// CHECK: }
