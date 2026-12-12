// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

// Parameters equal to their default are elided, as by mlir-opt.

"test.op"() {target = #rocdl.target} : () -> ()
"test.op"() {target = #rocdl.target<O = 2, triple = "amdgcn-amd-amdhsa", chip = "gfx900", abi = "600">} : () -> ()
"test.op"() {target = #rocdl.target<chip = "gfx90a", flags = {fast, no_wave64}>} : () -> ()
"test.op"() {target = #rocdl.target<O = 3, triple = "amdgcn-amd-amdhsa", chip = "gfx942", features = "+sramecc,-xnack", abi = "500", link = ["ocml.bc", "ockl.bc"]>} : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    "test.op"() {target = #rocdl.target} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #rocdl.target} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #rocdl.target<chip = "gfx90a", flags = {fast, no_wave64}>} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #rocdl.target<O = 3, chip = "gfx942", features = "+sramecc,-xnack", abi = "500", link = ["ocml.bc", "ockl.bc"]>} : () -> ()
// CHECK-NEXT:  }
