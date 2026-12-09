// RUN: scair-opt %s | mlir-opt --mlir-print-op-generic | scair-opt | filecheck %s

// Parameters equal to their default are elided, as by mlir-opt.

"test.op"() {target = #nvvm.target} : () -> ()
"test.op"() {target = #nvvm.target<O = 2, triple = "nvptx64-nvidia-cuda", chip = "sm_50", verifyTarget = true>} : () -> ()
"test.op"() {target = #nvvm.target<chip = "sm_90", flags = {fast}>} : () -> ()
"test.op"() {target = #nvvm.target<O = 3, triple = "nvptx64-nvidia-cuda", chip = "sm_80", features = "+ptx80", link = ["libdevice.bc", "extra.bc"], verifyTarget = false>} : () -> ()

// CHECK:       builtin.module {
// CHECK-NEXT:    "test.op"() {target = #nvvm.target} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #nvvm.target} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #nvvm.target<chip = "sm_90", flags = {fast}>} : () -> ()
// CHECK-NEXT:    "test.op"() {target = #nvvm.target<O = 3, chip = "sm_80", features = "+ptx80", link = ["libdevice.bc", "extra.bc"], verifyTarget = false>} : () -> ()
// CHECK-NEXT:  }
