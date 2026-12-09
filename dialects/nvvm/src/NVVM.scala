package scair.dialects.nvvm

import fastparse.*
import scair.clair.*
import scair.dialects.builtin.*
import scair.dialects.llvm.StructType
import scair.ir.*
import scair.parse.*
import scair.print.Printer

// ███╗░░██╗ ██╗░░░██╗ ██╗░░░██╗ ███╗░░░███╗
// ████╗░██║ ██║░░░██║ ██║░░░██║ ████╗░████║
// ██╔██╗██║ ╚██╗░██╔╝ ╚██╗░██╔╝ ██╔████╔██║
// ██║╚████║ ░╚████╔╝░ ░╚████╔╝░ ██║╚██╔╝██║
// ██║░╚███║ ░░╚██╔╝░░ ░░╚██╔╝░░ ██║░╚═╝░██║
// ╚═╝░░╚══╝ ░░░╚═╝░░░ ░░░╚═╝░░░ ╚═╝░░░░░╚═╝

enum NVVMMemorySpace(spelling: String)
    extends EnumAttr("nvvm.memory_space", spelling):
  case Generic extends NVVMMemorySpace("generic")
  case Global extends NVVMMemorySpace("global")
  case Shared extends NVVMMemorySpace("shared")
  case Constant extends NVVMMemorySpace("constant")
  case Local extends NVVMMemorySpace("local")
  case Tensor extends NVVMMemorySpace("tensor")
  case SharedCluster extends NVVMMemorySpace("shared_cluster")

// TODO: flags and link are optional upstream; AttrDefs has no optional parameters
case class NVVMTargetAttr(
    O: IntegerAttr = IntegerAttr(IntData(2), I32),
    triple: StringData = StringData("nvptx64-nvidia-cuda"),
    chip: StringData = StringData("sm_50"),
    features: StringData = StringData(""),
    flags: DictionaryAttr = DictionaryAttr(Map.empty),
    link: ArrayAttribute[Attribute] = ArrayAttribute(),
    verifyTarget: IntegerAttr = IntegerAttr(IntData(1), I1),
) extends DerivedAttribute["nvvm.target"] derives AttrDefs:

  // MLIR's `struct(params)`: `key = value` for each non-default parameter.
  override def printParameters(p: Printer): Unit =
    if this != NVVMTargetAttr() then super.printParameters(p)

  override def printBody(p: Printer): Unit =
    val default = NVVMTargetAttr()
    val entries = Seq[(String, Printer => Unit)](
      "O" -> (_.print(O.value)),
      "triple" -> (_.print(triple)),
      "chip" -> (_.print(chip)),
      "features" -> (_.print(features)),
      "flags" -> (_.printAttrDict(flags.entries)),
      "link" -> (_.print(link)),
      "verifyTarget" -> (_.print("false")),
    ).zip(parameters.zip(default.parameters)).collect {
      case (entry, (value, d)) if value != d => entry
    }
    p.printListF(
      entries,
      (key, value) =>
        p.print(key, if key == "flags" then " =" else " = ")
        value(p),
    )

given AttributeCustomParser[NVVMTargetAttr]:

  override def parse[$: P](using Parser): P[NVVMTargetAttr] =
    P(super.parse.orElse(NVVMTargetAttr()))

  override def parseBody[$: P](using Parser): P[NVVMTargetAttr] =
    def entry(t: NVVMTargetAttr) = P(
      ("O" ~ "=" ~ decimalLiteralP)
        .map(o => t.copy(O = IntegerAttr(IntData(o), I32))) |
        ("triple" ~ "=" ~ stringLiteralP)
          .map(s => t.copy(triple = StringData(s))) |
        ("chip" ~ "=" ~ stringLiteralP).map(s => t.copy(chip = StringData(s))) |
        ("features" ~ "=" ~ stringLiteralP)
          .map(s => t.copy(features = StringData(s))) |
        ("flags" ~ "=" ~ dictionaryAttributeP).map(d => t.copy(flags = d)) |
        ("link" ~ "=" ~ attributeP).flatMap {
          case a: ArrayAttribute[Attribute @unchecked] => Pass(t.copy(link = a))
          case _ => Fail("expected an array of files to link")
        } | ("verifyTarget" ~ "=" ~ ("true" | "false").!).map(v =>
          t.copy(verifyTarget =
            IntegerAttr(IntData(if v == "true" then 1 else 0), I1)
          )
        )
    )
    def entries(t: NVVMTargetAttr): P[NVVMTargetAttr] =
      P(entry(t).flatMap(t => ("," ~ entries(t)) | Pass(t)))
    entries(NVVMTargetAttr())

enum ShflKind(spelling: String)
    extends EnumAttr("nvvm.shfl_kind", spelling)
    with OpaqueSyntaxAttribute:
  case Bfly extends ShflKind("bfly")
  case Up extends ShflKind("up")
  case Down extends ShflKind("down")
  case Idx extends ShflKind("idx")

  override def printParameters(p: Printer): Unit = p.print(" ", caseName)

enum MMALayout(spelling: String) extends EnumAttr("nvvm.mma_layout", spelling):
  case Row extends MMALayout("row")
  case Col extends MMALayout("col")

enum MMATypes(spelling: String) extends EnumAttr("nvvm.mma_type", spelling):
  case F16 extends MMATypes("f16")
  case F32 extends MMATypes("f32")
  case TF32 extends MMATypes("tf32")
  case U8 extends MMATypes("u8")
  case S8 extends MMATypes("s8")
  case S32 extends MMATypes("s32")
  case B1 extends MMATypes("b1")
  case U4 extends MMATypes("u4")
  case S4 extends MMATypes("s4")
  case BF16 extends MMATypes("bf16")
  case F64 extends MMATypes("f64")
  case E4M3 extends MMATypes("e4m3")
  case E5M2 extends MMATypes("e5m2")
  case E3M2 extends MMATypes("e3m2")
  case E2M3 extends MMATypes("e2m3")
  case E2M1 extends MMATypes("e2m1")

enum MMAB1Op(spelling: String) extends EnumAttr("nvvm.mma_b1op", spelling):
  case None extends MMAB1Op("none")
  case XorPopc extends MMAB1Op("xor_popc")
  case AndPopc extends MMAB1Op("and_popc")

enum MMAIntOverflow(spelling: String)
    extends EnumAttr("nvvm.mma_int_overflow", spelling):
  case Satfinite extends MMAIntOverflow("satfinite")
  case Wrapped extends MMAIntOverflow("wrapped")

case class MMAShapeAttr(m: IntData, n: IntData, k: IntData)
    extends DerivedAttribute["nvvm.shape"] derives AttrDefs:

  override def printBody(p: Printer): Unit =
    p.print("m = ", m, ", n = ", n, ", k = ", k)

given AttributeCustomParser[MMAShapeAttr]:

  override def parseBody[$: P](using Parser): P[MMAShapeAttr] =
    P(
      "m" ~ "=" ~ decimalLiteralP ~ "," ~ "n" ~ "=" ~ decimalLiteralP ~ "," ~
        "k" ~ "=" ~ decimalLiteralP
    ).map((m, n, k) => MMAShapeAttr(IntData(m), IntData(n), IntData(k)))

case class MmaSync(
    shape: MMAShapeAttr,
    b1Op: Option[MMAB1Op] = None,
    intOverflowBehavior: Option[MMAIntOverflow] = None,
    layoutA: MMALayout,
    layoutB: MMALayout,
    multiplicandAPtxType: Option[MMATypes] = None,
    multiplicandBPtxType: Option[MMATypes] = None,
    operandA: Seq[Operand[Attribute]],
    operandB: Seq[Operand[Attribute]],
    operandC: Seq[Operand[Attribute]],
    res: Result[StructType],
) extends DerivedOperation["nvvm.mma.sync"] derives OpDefs

case class ShflSync(
    thread_mask: Operand[IntegerType],
    `val`: Operand[IntegerType | FloatType],
    offset: Operand[IntegerType],
    mask_and_clamp: Operand[IntegerType],
    res: Result[IntegerType | FloatType | StructType],
    kind: ShflKind,
    return_value_and_is_valid: Option[UnitAttr] = None,
) extends DerivedOperation["nvvm.shfl.sync"] derives OpDefs

val NVVMDialect = summonDialect[
  (
      NVVMMemorySpace,
      NVVMTargetAttr,
      ShflKind,
      MMALayout,
      MMATypes,
      MMAB1Op,
      MMAIntOverflow,
      MMAShapeAttr,
  ),
  (MmaSync, ShflSync),
]
