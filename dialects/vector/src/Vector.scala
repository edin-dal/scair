package scair.dialects.vector

import scair.clair.*
import scair.dialects.builtin.*
import scair.ir.*

//
// ██╗░░░██╗ ███████╗ ░█████╗░ ████████╗ ░█████╗░ ██████╗░
// ██║░░░██║ ██╔════╝ ██╔══██╗ ╚══██╔══╝ ██╔══██╗ ██╔══██╗
// ╚██╗░██╔╝ █████╗░░ ██║░░╚═╝ ░░░██║░░░ ██║░░██║ ██████╔╝
// ░╚████╔╝░ ██╔══╝░░ ██║░░██╗ ░░░██║░░░ ██║░░██║ ██╔══██╗
// ░░╚██╔╝░░ ███████╗ ╚█████╔╝ ░░░██║░░░ ╚█████╔╝ ██║░░██║
// ░░░╚═╝░░░ ╚══════╝ ░╚════╝░ ░░░╚═╝░░░ ░╚════╝░ ╚═╝░░╚═╝
//

case class Load(
    base: Operand[MemrefType],
    indices: Seq[Operand[IndexType]] = Seq.empty,
    result: Result[VectorType],
    nontemporal: Option[IntegerAttr] = None,
    alignment: Option[IntegerAttr] = None,
) extends DerivedOperation["vector.load"] derives OpDefs

case class Store(
    valueToStore: Operand[VectorType],
    base: Operand[MemrefType],
    indices: Seq[Operand[IndexType]] = Seq.empty,
    nontemporal: Option[IntegerAttr] = None,
    alignment: Option[IntegerAttr] = None,
) extends DerivedOperation["vector.store"] derives OpDefs

case class Extract(
    source: Operand[VectorType],
    dynamic_position: Seq[Operand[IndexType]] = Seq.empty,
    static_position: DenseArrayAttr,
    result: Result[Attribute],
) extends DerivedOperation["vector.extract"]
    with Pure derives OpDefs

case class BitCast(
    source: Operand[VectorType],
    result: Result[VectorType],
) extends DerivedOperation["vector.bitcast"]
    with AssemblyFormat[
      "$source attr-dict `:` type($source) `to` type($result)"
    ]
    with Pure derives OpDefs

case class FromElements(
    elements: Seq[Operand[Attribute]],
    dest: Result[VectorType],
) extends DerivedOperation["vector.from_elements"]
    with Pure derives OpDefs

val VectorDialect = summonDialect[
  EmptyTuple,
  (Load, Store, Extract, BitCast, FromElements),
]
