package scair.dialects.arith

import fastparse.*
import scair.clair.*
import scair.dialects.arith.canonicalization.given
import scair.dialects.builtin.*
import scair.enums.*
import scair.ir.*
import scair.parse.Parser
import scair.print.Printer
import scair.utils.*

import scala.collection.immutable.*

//
// ░█████╗░ ██████╗░ ██╗ ████████╗ ██╗░░██╗
// ██╔══██╗ ██╔══██╗ ██║ ╚══██╔══╝ ██║░░██║
// ███████║ ██████╔╝ ██║ ░░░██║░░░ ███████║
// ██╔══██║ ██╔══██╗ ██║ ░░░██║░░░ ██╔══██║
// ██║░░██║ ██║░░██║ ██║ ░░░██║░░░ ██║░░██║
// ╚═╝░░╚═╝ ╚═╝░░╚═╝ ╚═╝ ░░░╚═╝░░░ ╚═╝░░╚═╝
//

/*≡==--==≡≡≡≡≡==--=≡≡*\
||       ENUMS       ||
\*≡==---==≡≡≡==---==≡*/

enum CmpIPredicate(name: String) extends I64Enum(name):
  case eq extends CmpIPredicate("eq")
  case ne extends CmpIPredicate("ne")
  case slt extends CmpIPredicate("slt")
  case sle extends CmpIPredicate("sle")
  case sgt extends CmpIPredicate("sgt")
  case sge extends CmpIPredicate("sge")
  case ult extends CmpIPredicate("ult")
  case ule extends CmpIPredicate("ule")
  case ugt extends CmpIPredicate("ugt")
  case uge extends CmpIPredicate("uge")

enum CmpFPredicate(name: String) extends I64Enum(name):
  case AlwaysFalse extends CmpFPredicate("false")
  case OEQ extends CmpFPredicate("oeq")
  case OGT extends CmpFPredicate("ogt")
  case OGE extends CmpFPredicate("oge")
  case OLT extends CmpFPredicate("olt")
  case OLE extends CmpFPredicate("ole")
  case ONE extends CmpFPredicate("one")
  case ORD extends CmpFPredicate("ord")
  case UEQ extends CmpFPredicate("ueq")
  case UGT extends CmpFPredicate("ugt")
  case UGE extends CmpFPredicate("uge")
  case ULT extends CmpFPredicate("ult")
  case ULE extends CmpFPredicate("ule")
  case UNE extends CmpFPredicate("une")
  case UNO extends CmpFPredicate("uno")
  case AlwaysTrue extends CmpFPredicate("true")

// TODO, think about providing bunch of helpers for this kind of attribute
enum FastMathFlag:
//   case none
  case reassoc
  case nnan
  case ninf
  case nsz
  case arcp
  case contract
  case afn
  // case fast

given Ordering[FastMathFlag] = Ordering.by(_.ordinal)

type FastMathFlags = SortedSet[FastMathFlag]

object FastMathFlags:
  val none: FastMathFlags = SortedSet.empty
  val reassoc: FastMathFlags = SortedSet(FastMathFlag.reassoc)
  val nnan: FastMathFlags = SortedSet(FastMathFlag.nnan)
  val ninf: FastMathFlags = SortedSet(FastMathFlag.ninf)
  val nsz: FastMathFlags = SortedSet(FastMathFlag.nsz)
  val arcp: FastMathFlags = SortedSet(FastMathFlag.arcp)
  val contract: FastMathFlags = SortedSet(FastMathFlag.contract)
  val afn: FastMathFlags = SortedSet(FastMathFlag.afn)

  val fast: FastMathFlags =
    reassoc | nnan | ninf | nsz | arcp | contract | afn

  def apply(flags: FastMathFlag*): FastMathFlags = SortedSet(flags*)

given AttributeCompanion[FastMathFlagsAttr]:
  override def name: String = "arith.fastmath"

  override def parseBody[$: P](using Parser): P[FastMathFlagsAttr] =
    P(
      ("none" | "reassoc" | "nnan" | "ninf" | "nsz" | "arcp" | "contract" |
        "afn" | "fast").!.rep(sep = ",")
    ).flatMap { parsedFlags =>
      if parsedFlags.isEmpty then
        Fail("FastMathFlagsAttr expects at least one flag")
      else
        val flags = parsedFlags
          .map(_ match
            case "none"     => FastMathFlags.none
            case "reassoc"  => FastMathFlags.reassoc
            case "nnan"     => FastMathFlags.nnan
            case "ninf"     => FastMathFlags.ninf
            case "nsz"      => FastMathFlags.nsz
            case "arcp"     => FastMathFlags.arcp
            case "contract" => FastMathFlags.contract
            case "afn"      => FastMathFlags.afn
            case "fast"     => FastMathFlags.fast
            // Unreachable per above logic; cf https://github.com/com-lihaoyi/fastparse/pull/335
            case f => throw new Exception(s"Invalid fastmath flag '$f'"))
          .reduce(_ | _)
        Pass(FastMathFlagsAttr(flags))
    }

case class FastMathFlagsAttr(val flags: FastMathFlags)
    extends DataAttribute[FastMathFlags] derives TransparentData:
  override def name = "arith.fastmath"
  override def data = flags

  override def printBody(p: Printer): Unit =
    flags match
      case FastMathFlags.none =>
        p.print("none")
      case FastMathFlags.fast =>
        p.print("fast")
      case _ =>
        p.printListF(
          flags,
          f =>
            p.print(f match
              case FastMathFlag.reassoc  => "reassoc"
              case FastMathFlag.nnan     => "nnan"
              case FastMathFlag.ninf     => "ninf"
              case FastMathFlag.nsz      => "nsz"
              case FastMathFlag.arcp     => "arcp"
              case FastMathFlag.contract => "contract"
              case FastMathFlag.afn      => "afn"),
          sep = ",",
        )

enum OverflowFlag:
  case nsw
  case nuw

given Ordering[OverflowFlag] = Ordering.by(_.ordinal)

type OverflowFlags = SortedSet[OverflowFlag]

object OverflowFlags:
  val none: OverflowFlags = SortedSet.empty
  val nsw: OverflowFlags = SortedSet(OverflowFlag.nsw)
  val nuw: OverflowFlags = SortedSet(OverflowFlag.nuw)

  def apply(flags: OverflowFlag*): OverflowFlags =
    SortedSet(flags*)

given AttributeCompanion[OverflowFlagsAttr]:
  override def name: String = "arith.overflow"

  override def parseBody[$: P](using Parser): P[OverflowFlagsAttr] =
    P(("none" | "nsw" | "nuw").!.rep(sep = ",")).flatMap { parsedFlags =>
      if parsedFlags.isEmpty then
        Fail("OverflowFlagsAttr expects at least one flag")
      else
        val flags = parsedFlags.map(_ match
          case "none" => OverflowFlags.none
          case "nsw"  => OverflowFlags.nsw
          case "nuw"  => OverflowFlags.nuw
          // Unreachable per above logic; cf https://github.com/com-lihaoyi/fastparse/pull/335
          case f => throw new Exception(s"Invalid overflow flag '$f'"))
          .reduce(_ | _)
        Pass(OverflowFlagsAttr(flags))
    }

case class OverflowFlagsAttr(val flags: OverflowFlags)
    extends DataAttribute[OverflowFlags] derives TransparentData:
  override def name = "arith.overflow"
  override def data = flags

  override def printBody(p: Printer): Unit =
    flags match
      case OverflowFlags.none =>
        p.print("none")
      case _ =>
        p.printListF(
          flags,
          f =>
            p.print(f match
              case OverflowFlag.nsw => "nsw"
              case OverflowFlag.nuw => "nuw"),
          sep = ",",
        )

/*≡==--==≡≡≡≡≡≡≡≡≡≡≡==--=≡≡*\
||  TYPES AND CONSTRAINTS  ||
\*≡==---==≡≡≡≡≡≡≡≡≡==---==≡*/

// TODO: this should constrain the IntegerType to be signless, i.e., i32, i8, etc.
// also, should be called SignlessIntegerOrIndexLike
type AnyIntegerType = IntegerType | IndexType
// TODO: element types of vectors and tensors are not constrained yet.
type SignlessIntegerOrIndexLike = AnyIntegerType | VectorType | TensorType
type FloatLike = FloatType | VectorType | TensorType
// TODO: This should constrain to specifically i1, MLIR's take at a boolean type.
// Not yet supported in the frontend.
type I1 = IntegerType
// TODO: This should constrain to specifically i64.
// Not yet supported in the frontend.
type I64 = IntegerType
// TODO: This should be encapsulated in a specific kind of enum attribute.
// This specific kind (not all enums...) are implemented as i64 attributes
// and only used differently in operation-level custom syntaxes (MLIR legacy, no fancy reason)
// So it's just as fine as long as doing generic syntax goes.
// TODO: Should be integerattr[i64] or smth but frontend doesn't support it yet.
type IntegerPredicate = IntegerAttr
// TODO: again, this should be constrained to be i1 specifically,
//       or vector or tensor of I1 (ie, bools)
type BoolLike = I1 | VectorType | TensorType

// TODO: same old same old
type SignlessIntegerOrFloatLike = IntegerType | FloatType | VectorType |
  TensorType

// TODO: this should be constrained to be a signless integer, or vector or tensor of a signless integer
type SignlessFixedWidthIntegerLike = IntegerType | VectorType | TensorType
// TODO: MemrefType here should be looked at more closely to how it is actually implemented in MLIR
type BitcastType = SignlessIntegerOrFloatLike | MemrefType
// TODO: this is specifically a memref type of anysignless integer or index
type IndexCastTypeConstraint = SignlessIntegerOrIndexLike | MemrefType

trait SameOperandsAndResultTypes extends Operation:

  override def traitVerify(): OK[Operation] =
    val operands = this.operands
    val results = this.results
    // Check against the first operand or result, without concatenating them.
    val first =
      if operands.nonEmpty then operands.head.typ
      else if results.nonEmpty then results.head.typ
      else return OK(this)
    if operands.forall(_.typ == first) && results.forall(_.typ == first) then
      OK(this)
    else
      Err(
        "All parameters of TypeConstraint must be of the same type in operation " +
          this.name
      )

trait SameOperandsAndResultShape extends Operation:

  override def traitVerify(): OK[Operation] =
    // gets rid of all unranked types already
    val params = (this.operands ++ this.results).map(_.typ).collect {
      case a: ShapedType => a
    }
    if params.isEmpty then OK(this)
    else
      val firstDim = params.head.getNumDims
      // check ranks of all parameters
      if params.map(_.getNumDims == firstDim).reduceLeft(_ && _) then OK(this)
      else
        Err(
          s"All parameters of operation '${this.name}' must have the same rank"
        )

trait SameInputOutputTensorDims extends Operation:

  override def traitVerify(): OK[Operation] =
    // gets rid of all unranked types already
    val params = (this.operands ++ this.results).map(_.typ).collect {
      case a: ShapedType => a
    }
    if params.isEmpty then OK(this)
    else
      val firstShape = params.head.getShape
      // checks if all parameters have the same shape
      if params.map(_.getShape == firstShape).reduceLeft(_ && _) then OK(this)
      else
        Err(
          s"All parameters of operation '${this.name}' must have compatible shape"
        )

trait AllTypesMatch(values: Attribute*) extends Operation:

  override def traitVerify(): OK[Operation] =
    if values.isEmpty then OK(this)
    else
      val first = values.head
      if values.tail.forall(_ == first) then OK(this)
      else
        Err(
          "All parameters of AllTypesMatch must be of the same type in operation " +
            this.name
        )

trait BooleanConditionOrMatchingShape(condition: Attribute, result: Attribute)
    extends Operation:

  override def traitVerify(): OK[Operation] =
    condition match
      case IntegerType(IntData(1), Signless) => OK(this)
      case x: ShapedType                     =>
        result match
          case y: ShapedType =>
            if x.getShape == y.getShape then OK(this)
            else
              Err(
                s"Condition must be a I1 boolean, or the result of operation '${this
                    .name}' must have the same shape as the condition, but got ${x
                    .getShape} and ${y.getShape}"
              )
          case _ =>
            Err(
              s"Condition must be a I1 boolean, or a shaped type in operation '${this
                  .name}'"
            )
      case _ =>
        Err(
          s"Condition must be a I1 boolean, or a shaped type in operation '${this
              .name}'"
        )

/*≡==--==≡≡≡≡≡≡≡≡≡==--=≡≡*\
||  OPERATION DEFINTION  ||
\*≡==---==≡≡≡≡≡≡≡==---==≡*/

case class AddF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.addf"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class AddI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val overflowFlags: OverflowFlagsAttr = OverflowFlagsAttr(OverflowFlags.none),
) extends DerivedOperation["arith.addi"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class AddUIExtendedOp(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val overflow: Result[BoolLike],
) extends DerivedOperation["arith.addui_extended"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class AndI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.andi"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class BitCast(
    val in: Operand[BitcastType],
    val out: Result[BitcastType],
) extends DerivedOperation["arith.bitcast"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

// TODO: Upstream these are `ConditionallySpeculatable`, speculatable when
//       integer range analysis can prove the divisor non-zero (and, signed, not
//       -1). With no such analysis here they stay unspeculatable, which is
//       conservative.
case class CeilDivSi(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.ceildivsi"]
    with SameOperandsAndResultTypes
    with NoMemoryEffect derives OpDefs

case class CeilDivUi(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.ceildivui"]
    with SameOperandsAndResultTypes
    with NoMemoryEffect derives OpDefs

case class CmpF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[BoolLike],
    val predicate: CmpFPredicate,
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.cmpf"]
    with Pure derives OpDefs

case class CmpI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[BoolLike],
    val predicate: CmpIPredicate,
) extends DerivedOperation["arith.cmpi"]
    with Pure derives OpDefs

case class Constant(
    val value: Attribute,
    val result: Result[Attribute],
) extends DerivedOperation["arith.constant"]
    with Pure
    with ConstantLike(value) derives OpDefs

case class DivF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.divf"]
    with SameOperandsAndResultTypes
    with Pure derives OpDefs

case class DivSI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val isExact: Option[UnitAttr] = None,
) extends DerivedOperation["arith.divsi"]
    with SameOperandsAndResultTypes
    with NoMemoryEffect derives OpDefs

case class DivUI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val isExact: Option[UnitAttr] = None,
) extends DerivedOperation["arith.divui"]
    with SameOperandsAndResultTypes
    with NoMemoryEffect derives OpDefs

case class ExtF(
    val in: Operand[FloatLike],
    val out: Result[FloatLike],
    val fastmath: Option[FastMathFlagsAttr] = None,
) extends DerivedOperation["arith.extf"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class ExtSI(
    val in: Operand[SignlessFixedWidthIntegerLike],
    val out: Result[SignlessFixedWidthIntegerLike],
) extends DerivedOperation["arith.extsi"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class ExtUI(
    val in: Operand[SignlessFixedWidthIntegerLike],
    val out: Result[SignlessFixedWidthIntegerLike],
) extends DerivedOperation["arith.extui"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class FloorDivSI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.floordivsi"]
    with SameOperandsAndResultTypes
    with Pure derives OpDefs

case class FPToSI(
    val in: Operand[FloatLike],
    val out: Result[SignlessFixedWidthIntegerLike],
) extends DerivedOperation["arith.fptosi"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims derives OpDefs

case class FPToUI(
    val in: Operand[FloatLike],
    val out: Result[SignlessFixedWidthIntegerLike],
) extends DerivedOperation["arith.fptoui"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class IndexCast(
    val in: Operand[IndexCastTypeConstraint],
    val result: Result[IndexCastTypeConstraint],
) extends DerivedOperation["arith.index_cast"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class IndexCastUI(
    val in: Operand[IndexCastTypeConstraint],
    val result: Result[IndexCastTypeConstraint],
) extends DerivedOperation["arith.index_castui"]
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims
    with Pure derives OpDefs

case class MaximumF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.maximumf"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MaxNumF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.maxnumf"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MaxSI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.maxsi"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MaxUI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.maxui"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MinimumF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.minimumf"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MinNumF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.minnumf"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MinSI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.minsi"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MinUI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.minui"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class MulF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.mulf"]
    with Pure
    with Commutative derives OpDefs

case class MulI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val overflowFlags: OverflowFlagsAttr = OverflowFlagsAttr(OverflowFlags.none),
) extends DerivedOperation["arith.muli"]
    with Pure
    with Commutative derives OpDefs

case class MulSIExtended(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val low: Result[SignlessIntegerOrIndexLike],
    val high: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.mulsi_extended"]
    with AllTypesMatch(lhs.typ, rhs.typ, low.typ, high.typ)
    with Pure
    with Commutative derives OpDefs

case class MulUIExtended(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val low: Result[SignlessIntegerOrIndexLike],
    val high: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.mului_extended"]
    with AllTypesMatch(lhs.typ, rhs.typ, low.typ, high.typ)
    with Pure
    with Commutative derives OpDefs

case class NegF(
    val operand: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.negf"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class OrI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.ori"]
    with SameOperandsAndResultTypes
    with Pure
    with Commutative derives OpDefs

case class RemF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.remf"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class RemSI(
    lhs: Operand[SignlessIntegerOrIndexLike],
    rhs: Operand[SignlessIntegerOrIndexLike],
    result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.remsi"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class RemUI(
    lhs: Operand[SignlessIntegerOrIndexLike],
    rhs: Operand[SignlessIntegerOrIndexLike],
    result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.remui"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class ScalingExtF(
    val in: Operand[FloatLike],
    val scale: Operand[FloatLike],
    val out: Result[FloatLike],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.scaling_extf"]
    with Pure
    with SameInputOutputTensorDims derives OpDefs

case class ScalingTruncF(
    val in: Operand[FloatLike],
    val scale: Operand[FloatLike],
    val out: Result[FloatLike],
    // TODO: val roundingmode: Option[RoundingModeAttr],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.scaling_truncf"]
    with Pure
    with SameInputOutputTensorDims derives OpDefs

case class SelectOp(
    val condition: Operand[BoolLike],
    val trueValue: Operand[TypeAttribute],
    val falseValue: Operand[TypeAttribute],
    val result: Result[TypeAttribute],
) extends DerivedOperation["arith.select"]
    with Pure
    with BooleanConditionOrMatchingShape(condition.typ, result.typ)
    with AllTypesMatch(trueValue.typ, falseValue.typ, result.typ) derives OpDefs

case class ShLI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val overflowFlags: OverflowFlagsAttr = OverflowFlagsAttr(OverflowFlags.none),
) extends DerivedOperation["arith.shli"]
    with SameOperandsAndResultTypes derives OpDefs

case class ShRSI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val isExact: Option[UnitAttr] = None,
) extends DerivedOperation["arith.shrsi"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class ShRUI(
    val lhs: Operand[SignlessIntegerOrIndexLike],
    val rhs: Operand[SignlessIntegerOrIndexLike],
    val result: Result[SignlessIntegerOrIndexLike],
    val isExact: Option[UnitAttr] = None,
) extends DerivedOperation["arith.shrui"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class SIToFP(
    in: Operand[SignlessFixedWidthIntegerLike],
    out: Result[FloatLike],
) extends DerivedOperation["arith.sitofp"]
    with Pure
    with SameOperandsAndResultShape
    with SameInputOutputTensorDims derives OpDefs

case class SubF(
    val lhs: Operand[FloatLike],
    val rhs: Operand[FloatLike],
    val result: Result[FloatLike],
    val fastmath: Option[FastMathFlagsAttr] = None,
) extends DerivedOperation["arith.subf"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class SubI(
    lhs: Operand[SignlessIntegerOrIndexLike],
    rhs: Operand[SignlessIntegerOrIndexLike],
    result: Result[SignlessIntegerOrIndexLike],
    val overflowFlags: OverflowFlagsAttr = OverflowFlagsAttr(OverflowFlags.none),
) extends DerivedOperation["arith.subi"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class TruncF(
    val in: Operand[FloatLike],
    val out: Result[FloatLike],
    // TODO: val roundingmode: Option[RoundingModeAttr],
    val fastmath: FastMathFlagsAttr = FastMathFlagsAttr(FastMathFlags.none),
) extends DerivedOperation["arith.truncf"]
    with SameOperandsAndResultShape
    with Pure
    with SameInputOutputTensorDims derives OpDefs

case class TruncI(
    val in: Operand[SignlessFixedWidthIntegerLike],
    val out: Result[SignlessFixedWidthIntegerLike],
    val overflowFlags: OverflowFlagsAttr = OverflowFlagsAttr(OverflowFlags.none),
) extends DerivedOperation["arith.trunci"]
    with Pure
    with SameOperandsAndResultTypes derives OpDefs

case class UIToFP(
    val in: Operand[SignlessFixedWidthIntegerLike],
    val out: Result[FloatLike],
) extends DerivedOperation["arith.uitofp"]
    with SameOperandsAndResultShape
    with Pure
    with SameInputOutputTensorDims derives OpDefs

case class XOrI(
    lhs: Operand[SignlessIntegerOrIndexLike],
    rhs: Operand[SignlessIntegerOrIndexLike],
    result: Result[SignlessIntegerOrIndexLike],
) extends DerivedOperation["arith.xori"]
    with Pure
    with SameOperandsAndResultTypes
    with Commutative derives OpDefs

val ArithDialect =
  summonDialect[
    (FastMathFlagsAttr, OverflowFlagsAttr),
    (
        AddF,
        AddI,
        AddUIExtendedOp,
        AndI,
        BitCast,
        CeilDivSi,
        CeilDivUi,
        CmpF,
        CmpI,
        Constant,
        DivF,
        DivSI,
        DivUI,
        ExtF,
        ExtSI,
        ExtUI,
        FloorDivSI,
        FPToSI,
        FPToUI,
        IndexCast,
        IndexCastUI,
        MaximumF,
        MaxNumF,
        MaxSI,
        MaxUI,
        MinimumF,
        MinNumF,
        MinSI,
        MinUI,
        MulF,
        MulI,
        MulSIExtended,
        MulUIExtended,
        NegF,
        OrI,
        RemF,
        RemSI,
        RemUI,
        ScalingExtF,
        ScalingTruncF,
        SelectOp,
        ShLI,
        ShRSI,
        ShRUI,
        SIToFP,
        SubF,
        SubI,
        TruncF,
        TruncI,
        UIToFP,
        XOrI,
        IndexCast,
    ),
  ]
