package scair

import fastparse.Parsed
import org.scalatest.flatspec.AnyFlatSpec
import scair.dialects.arith.given
import scair.dialects.arith.OverflowFlags
import scair.dialects.arith.OverflowFlagsAttr
import scair.dialects.builtin.*
import scair.dialects.llvm.*
import scair.ir.*
import scair.parse.Parser
import scair.print.AssemblyPrinter

import java.io.StringWriter

class AttributeBodyTest extends AnyFlatSpec:

  private val context = MLContext()
  context.registerDialect(LLVMDialect)
  private val parser = new Parser(context)

  private def checkBody[T <: Attribute](attr: T, expected: String)(using
      companion: AttributeCompanion[T]
  ): Unit =
    val out = StringWriter()
    attr.printBody(AssemblyPrinter(p = out))
    assert(out.toString == expected)
    val parsed = parser
      .parse(s"$expected>", companion.parseBody(using _, parser))
    assert(parsed == Parsed.Success(attr, expected.length))

  "Attribute bodies" should "preserve custom punctuation and elided defaults" in {
    checkBody(Ptr(), "0")
    assert(Ptr().toString == "!llvm.ptr")
    checkBody(StructType(ArrayAttribute(I32, Ptr())), "(i32, !llvm.ptr)")
    checkBody(OverflowFlagsAttr(OverflowFlags.nsw), "nsw")
  }

  it should
    "parse derived and builtin bodies with the attribute's own grammar" in {
      checkBody(VoidType(), "")
      checkBody(
        TargetFeaturesAttr(ArrayAttribute(StringData("a>b"))),
        "[\"a>b\"]",
      )
      val companion = summon[AttributeCompanion[TargetFeaturesAttr]]
      val parsed = parser.parse("i32>", companion.parseBody(using _, parser))
      assert(parsed.isInstanceOf[Parsed.Failure])
    }
