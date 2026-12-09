package scair.ir

import fastparse.*
import scair.dialects.builtin.IntegerAttr
import scair.parse.Parser
import scair.print.AssemblyPrinter
import scair.print.Printer
import scair.utils.OK

import java.io.StringWriter

//
// ░█████╗░ ████████╗ ████████╗ ██████╗░ ██╗ ██████╗░ ██╗░░░██╗ ████████╗ ███████╗
// ██╔══██╗ ╚══██╔══╝ ╚══██╔══╝ ██╔══██╗ ██║ ██╔══██╗ ██║░░░██║ ╚══██╔══╝ ██╔════╝
// ███████║ ░░░██║░░░ ░░░██║░░░ ██████╔╝ ██║ ██████╦╝ ██║░░░██║ ░░░██║░░░ █████╗░░
// ██╔══██║ ░░░██║░░░ ░░░██║░░░ ██╔══██╗ ██║ ██╔══██╗ ██║░░░██║ ░░░██║░░░ ██╔══╝░░
// ██║░░██║ ░░░██║░░░ ░░░██║░░░ ██║░░██║ ██║ ██████╦╝ ╚██████╔╝ ░░░██║░░░ ███████╗
// ╚═╝░░╚═╝ ░░░╚═╝░░░ ░░░╚═╝░░░ ╚═╝░░╚═╝ ╚═╝ ╚═════╝░ ░╚═════╝░ ░░░╚═╝░░░ ╚══════╝
//

/*≡==--==≡≡≡≡==--=≡≡*\
||    ATTRIBUTES    ||
\*≡==---==≡≡==---==≡*/

sealed trait Attribute:
  def name: String
  def prefix: String = "#"
  def customVerify(): OK[Unit] = OK()

  /** Prints the body for a caller that supplies its own delimiters and spacing.
    * Punctuation within the body is part of the attribute's grammar.
    */
  def printBody(p: Printer): Unit

  /** Prints the suffix after the mnemonic, delimiters included. Both the pretty
    * and the opaque wrapper use it. Defaults to the bracketed body.
    */
  def printParameters(p: Printer): Unit =
    p.print("<")
    printBody(p)
    p.print(">")

  def customPrint(p: Printer): Unit =
    given indentLevel: Int = 0
    p.print(prefix, name)
    printParameters(p)

  override def toString(): String =
    val out = StringWriter()
    val p = AssemblyPrinter(p = out)
    customPrint(p)
    p.flush()
    out.toString()

  /*
   * Return an error message wrapping this attribute. Purposefully shadowing the Err
   * constructor in an Operation's body, to just automatically wrap the error message
   * with the attribute that caused it, without having to explicitly pass 'this' every
   * time.
   */
  def Err(msg: String, obj: Option[AnyRef] = Some(this)) = scair.utils
    .Err(msg, obj)

/** Prints a dialect attribute or type with the opaque wrapper
  * `#dialect<mnemonic suffix>` instead of `#dialect.mnemonic suffix`.
  */
trait OpaqueSyntaxAttribute extends Attribute:

  override def customPrint(p: Printer): Unit =
    val Array(dialect, mnemonic) = name.split("\\.", 2): @unchecked
    p.print(prefix, dialect, "<", mnemonic)
    printParameters(p)
    p.print(">")

trait TypeAttribute extends Attribute:
  override def prefix: String = "!"

trait IntegerEnumAttr extends Attribute:
  def ordinalIntAttr: IntegerAttr

  override def printBody(p: Printer): Unit = p.print(ordinalIntAttr)

  override def printParameters(p: Printer): Unit = ()

  override def customPrint(p: Printer): Unit = printBody(p)

object EnumAttr:

  inline given enumAttrCompanion[E <: EnumAttr]: AttributeCompanion[E] =
    scair.enums.EnumAttrCompanion[E](scair.enums.enumValues[E].toSeq)

abstract class EnumAttr(val enumName: String, val caseName: String)
    extends Attribute
    with scala.reflect.Enum:

  override def name: String = enumName

  override def printBody(p: Printer): Unit = p.print(caseName)

abstract trait ParametrizedAttribute() extends Attribute:

  def parameters: Seq[Attribute]

  override def printBody(p: Printer): Unit = p.printListF(parameters, p.print)

  override def printParameters(p: Printer): Unit =
    if parameters.nonEmpty then super.printParameters(p)

object DataAttribute:
  // Make all DataAttributes implicitely convertible to their held data.
  given [D]: Conversion[DataAttribute[D], D] = _.data

/** An attribute holding one arbitrary value.
  *
  * @note
  *   `name` is deliberately left abstract rather than taken as a constructor
  *   parameter: it is a per-class constant, and a parameter would store a
  *   reference to the same string in every instance. Subclasses override it
  *   with a literal.
  */
abstract trait DataAttribute[D] extends Attribute:

  def data: D

  override def printBody(p: Printer): Unit = p.print(data.toString)

  override def equals(attr: Any): Boolean =
    (this eq attr.asInstanceOf[AnyRef]) ||
      (attr match
        // getClass already implies equal names, name being a per-class constant.
        case x: DataAttribute[?] =>
          x.getClass == this.getClass && x.data == this.data
        case _ => false)

trait AttributeCompanion[T <: Attribute]:
  def name: String

  /** Parses the body emitted by `Attribute.printBody`. The caller owns the
    * enclosing delimiters.
    */
  def parseBody[$: P](using Parser): P[T]

  /** Parses the suffix emitted by `Attribute.printParameters`. */
  def parse[$: P](using Parser): P[T] = P("<" ~ parseBody ~ ">")

  export scair.parse.whitespace

trait AliasedAttribute(val alias: String) extends Attribute
