package scair.dialects

import scair.dialects.affine.AffineDialect
import scair.dialects.arith.ArithDialect
import scair.dialects.builtin.BuiltinDialect
import scair.dialects.cf.CfDialect
import scair.dialects.cmath.cmath
import scair.dialects.complex.Complex
import scair.dialects.func.FuncDialect
import scair.dialects.gpu.GPUDialect
import scair.dialects.irdl.IRDL
import scair.dialects.linalg.LinalgDialect
import scair.dialects.lingodb.*
import scair.dialects.llvm.LLVMDialect
import scair.dialects.math.MathDialect
import scair.dialects.memref.MemrefDialect
import scair.dialects.nvgpu.NVGPUDialect
import scair.dialects.nvvm.NVVMDialect
import scair.dialects.rocdl.ROCDLDialect
import scair.dialects.scf.SCFDialect
import scair.dialects.tensor.TensorDialect
import scair.dialects.test.Test
import scair.dialects.vector.VectorDialect
import scair.ir.Dialect

//
// ░█████╗░ ██╗░░░░░ ██╗░░░░░
// ██╔══██╗ ██║░░░░░ ██║░░░░░
// ███████║ ██║░░░░░ ██║░░░░░
// ██╔══██║ ██║░░░░░ ██║░░░░░
// ██║░░██║ ███████╗ ███████╗
// ╚═╝░░╚═╝ ╚══════╝ ╚══════╝
//
// ██████╗░ ██╗ ░█████╗░ ██╗░░░░░ ███████╗ ░█████╗░ ████████╗ ░██████╗
// ██╔══██╗ ██║ ██╔══██╗ ██║░░░░░ ██╔════╝ ██╔══██╗ ╚══██╔══╝ ██╔════╝
// ██║░░██║ ██║ ███████║ ██║░░░░░ █████╗░░ ██║░░╚═╝ ░░░██║░░░ ╚█████╗░
// ██║░░██║ ██║ ██╔══██║ ██║░░░░░ ██╔══╝░░ ██║░░██╗ ░░░██║░░░ ░╚═══██╗
// ██████╔╝ ██║ ██║░░██║ ███████╗ ███████╗ ╚█████╔╝ ░░░██║░░░ ██████╔╝
// ╚═════╝░ ╚═╝ ╚═╝░░╚═╝ ╚══════╝ ╚══════╝ ░╚════╝░ ░░░╚═╝░░░ ╚═════╝░
//

val allDialects: Seq[Dialect] =
  Seq(
    BuiltinDialect,
    Complex,
    MathDialect,
    Test,
    IRDL,
    ArithDialect,
    MemrefDialect,
    cmath,
    AffineDialect,
    FuncDialect,
    CfDialect,
    LLVMDialect,
    NVVMDialect,
    ROCDLDialect,
    SCFDialect,
    DbDialect,
    TuplesDialect,
    RelAlgDialect,
    SubopDialect,
    LinalgDialect,
    GPUDialect,
    NVGPUDialect,
    TensorDialect,
    VectorDialect,
  )
