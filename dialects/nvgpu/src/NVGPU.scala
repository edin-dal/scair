package scair.dialects.nvgpu

import scair.clair.*
import scair.dialects.builtin.*
import scair.ir.*

//
// ███╗░░██╗ ██╗░░░██╗ ░██████╗░ ██████╗░ ██╗░░░██╗
// ████╗░██║ ██║░░░██║ ██╔════╝░ ██╔══██╗ ██║░░░██║
// ██╔██╗██║ ╚██╗░██╔╝ ██║░░██╗░ ██████╔╝ ██║░░░██║
// ██║╚████║ ░╚████╔╝░ ██║░░╚██╗ ██╔═══╝░ ██║░░░██║
// ██║░╚███║ ░░╚██╔╝░░ ╚██████╔╝ ██║░░░░░ ╚██████╔╝
// ╚═╝░░╚══╝ ░░░╚═╝░░░ ░╚═════╝░ ╚═╝░░░░░ ░╚═════╝░
//

case class LdMatrix(
    srcMemref: Operand[MemrefType],
    indices: Seq[Operand[IndexType]] = Seq.empty,
    res: Result[VectorType],
    transpose: IntegerAttr,
    numTiles: IntegerAttr,
) extends DerivedOperation["nvgpu.ldmatrix"] derives OpDefs

val NVGPUDialect = summonDialect[EmptyTuple, Tuple1[LdMatrix]]
