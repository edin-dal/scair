package scair.dialects.rocdl

import fastparse.*
import scair.clair.*
import scair.dialects.builtin.*
import scair.ir.*
import scair.parse.*
import scair.print.Printer

// ██████╗░ ░█████╗░ ░█████╗░ ██████╗░ ██╗░░░░░
// ██╔══██╗ ██╔══██╗ ██╔══██╗ ██╔══██╗ ██║░░░░░
// ██████╔╝ ██║░░██║ ██║░░╚═╝ ██║░░██║ ██║░░░░░
// ██╔══██╗ ██║░░██║ ██║░░██╗ ██║░░██║ ██║░░░░░
// ██║░░██║ ╚█████╔╝ ╚█████╔╝ ██████╔╝ ███████╗
// ╚═╝░░╚═╝ ░╚════╝░ ░╚════╝░ ╚═════╝░ ╚══════╝

// TODO: flags and link are optional upstream; AttrDefs has no optional parameters
case class ROCDLTargetAttr(
    O: IntegerAttr = IntegerAttr(IntData(2), I32),
    triple: StringData = StringData("amdgcn-amd-amdhsa"),
    chip: StringData = StringData("gfx900"),
    features: StringData = StringData(""),
    abi: StringData = StringData("600"),
    flags: DictionaryAttr = DictionaryAttr(Map.empty),
    link: ArrayAttribute[Attribute] = ArrayAttribute(),
) extends DerivedAttribute["rocdl.target"] derives AttrDefs:

  // MLIR's `struct(params)`: `key = value` for each non-default parameter.
  override def printParameters(p: Printer): Unit =
    if this != ROCDLTargetAttr() then super.printParameters(p)

  override def printBody(p: Printer): Unit =
    val default = ROCDLTargetAttr()
    val entries = Seq[(String, Printer => Unit)](
      "O" -> (_.print(O.value)),
      "triple" -> (_.print(triple)),
      "chip" -> (_.print(chip)),
      "features" -> (_.print(features)),
      "abi" -> (_.print(abi)),
      "flags" -> (_.print(flags)),
      "link" -> (_.print(link)),
    ).zip(parameters.zip(default.parameters)).collect {
      case (entry, (value, d)) if value != d => entry
    }
    p.printListF(
      entries,
      (key, value) =>
        p.print(key, " = ")
        value(p),
    )

given AttributeCustomParser[ROCDLTargetAttr]:

  override def parse[$: P](using Parser): P[ROCDLTargetAttr] =
    P(super.parse.orElse(ROCDLTargetAttr()))

  override def parseBody[$: P](using Parser): P[ROCDLTargetAttr] =
    def entry(t: ROCDLTargetAttr) = P(
      ("O" ~ "=" ~ decimalLiteralP)
        .map(o => t.copy(O = IntegerAttr(IntData(o), I32))) |
        ("triple" ~ "=" ~ stringLiteralP)
          .map(s => t.copy(triple = StringData(s))) |
        ("chip" ~ "=" ~ stringLiteralP).map(s => t.copy(chip = StringData(s))) |
        ("features" ~ "=" ~ stringLiteralP)
          .map(s => t.copy(features = StringData(s))) |
        ("abi" ~ "=" ~ stringLiteralP).map(s => t.copy(abi = StringData(s))) |
        ("flags" ~ "=" ~ dictionaryAttributeP).map(d => t.copy(flags = d)) |
        ("link" ~ "=" ~ attributeP).flatMap {
          case a: ArrayAttribute[Attribute @unchecked] => Pass(t.copy(link = a))
          case _ => Fail("expected an array of files to link")
        }
    )
    def entries(t: ROCDLTargetAttr): P[ROCDLTargetAttr] =
      P(entry(t).flatMap(t => ("," ~ entries(t)) | Pass(t)))
    entries(ROCDLTargetAttr())

val ROCDLDialect = summonDialect[Tuple1[ROCDLTargetAttr], EmptyTuple]
