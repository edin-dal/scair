import org.scalatest.flatspec.*
import org.scalatest.matchers.should.Matchers.*
import scair.MLContext
import scair.dialects.builtin.*
import scair.ir.*
import scair.parse.Parser
import scair.print.AssemblyPrinter
import scair.transformations.*

import java.io.StringWriter

class DialectConversionTest extends AnyFlatSpec:

  /** Parses `text` as a module and returns it. */
  def parseModule(text: String): Operation =
    Parser(MLContext(), allowUnregisteredDialect = true).parse(text).get.value

  /** Renders `op` for comparison. */
  def render(op: Operation): String =
    val out = StringWriter()
    AssemblyPrinter(p = out).print(op)
    out.toString()

  val i32ToI64 = typeConversion { case I32 => I64 }

  /** Converts the named operations by rebuilding them with converted operands
    * and result types.
    */
  def convertNamed(names: String*) = conversionPattern {
    case op if names.contains(op.name) =>
      UnregisteredOperation(op.name)(
        operands = adaptor.operands,
        results = op.results.flatMap(r => convertTypes(r.typ)).map(Result(_)),
        regions = op.detachedRegions,
      )
  }

  def convert(
      module: Operation,
      types: Seq[TypeConversionPattern],
      patterns: Seq[ConversionPattern],
  ): Operation =
    ConversionDriver(TypeConverter(types), patterns).convert(module)
    module

  /** The module `input` converts to, given the patterns enabled. */
  def converted(
      input: String,
      types: Seq[TypeConversionPattern],
      patterns: Seq[ConversionPattern],
  ): String =
    render(convert(parseModule(input), types, patterns))

  /** A region whose block takes an argument its body uses. */
  val RegionWithArgument = """
"test.region"() ({
^bb0(%arg: i32):
  %0 = "test.consume"(%arg) : (i32) -> i32
  "test.sink"(%0) : (i32) -> ()
}) : () -> ()
"""

  /** A definition, a use of it, and a use of that. */
  val ProduceConsumeSink = """
%0 = "test.produce"() : () -> i32
%1 = "test.consume"(%0) : (i32) -> i32
"test.sink"(%1) : (i32) -> ()
"""

  "A conversion with no patterns" should "leave the IR untouched" in {
    val module = parseModule("""
%0 = "test.produce"() : () -> i32
"test.sink"(%0) : (i32) -> ()
""")
    val before = render(module)
    val block = module.regions.head.blocks.head
    val ops = block.operations.toSeq

    convert(module, Seq.empty, Seq.empty)

    render(module) shouldEqual before
    // Nothing was rebuilt: the very same blocks and operations are in place.
    module.regions.head.blocks.head should be theSameInstanceAs block
    block.operations.toSeq shouldEqual ops
  }

  "A conversion covering every operation" should "emit no cast" in {
    converted(
      ProduceConsumeSink,
      Seq(i32ToI64),
      Seq(convertNamed("test.produce", "test.consume", "test.sink")),
    ) shouldEqual """builtin.module {
  %0 = "test.produce"() : () -> i64
  %1 = "test.consume"(%0) : (i64) -> i64
  "test.sink"(%1) : (i64) -> ()
}
"""
  }

  "An unconverted user of a converted value" should "get a cast back" in {
    converted(
      ProduceConsumeSink,
      Seq(i32ToI64),
      Seq(convertNamed("test.produce", "test.consume")),
    ) shouldEqual """builtin.module {
  %0 = "test.produce"() : () -> i64
  %1 = "test.consume"(%0) : (i64) -> i64
  %2 = "builtin.unrealized_conversion_cast"(%1) : (i64) -> i32
  "test.sink"(%2) : (i32) -> ()
}
"""
  }

  "A converted user of an unconverted value" should
    "get a cast to the converted type" in {
      val module = parseModule("""
%0 = "test.produce"() : () -> i32
%1 = "test.consume"(%0) : (i32) -> i32
"test.sink"(%1) : (i32) -> ()
""")

      convert(module, Seq(i32ToI64), Seq(convertNamed("test.consume")))

      render(module) shouldEqual """builtin.module {
  %0 = "test.produce"() : () -> i32
  %1 = "builtin.unrealized_conversion_cast"(%0) : (i32) -> i64
  %2 = "test.consume"(%1) : (i64) -> i64
  %3 = "builtin.unrealized_conversion_cast"(%2) : (i64) -> i32
  "test.sink"(%3) : (i32) -> ()
}
"""
    }

  "Two unconverted uses of a converted value" should
    "share one cast, placed at the definition" in {
      val module = parseModule("""
%0 = "test.produce"() : () -> i32
"test.sink"(%0) : (i32) -> ()
"test.other"(%0) : (i32) -> ()
""")

      convert(module, Seq(i32ToI64), Seq(convertNamed("test.produce")))

      render(module) shouldEqual """builtin.module {
  %0 = "test.produce"() : () -> i64
  %1 = "builtin.unrealized_conversion_cast"(%0) : (i64) -> i32
  "test.sink"(%1) : (i32) -> ()
  "test.other"(%1) : (i32) -> ()
}
"""
    }

  "The block arguments of a converted operation" should "be converted too" in {
    converted(
      RegionWithArgument,
      Seq(i32ToI64),
      Seq(convertNamed("test.region", "test.consume", "test.sink")),
    ) shouldEqual """builtin.module {
  "test.region"() ({
  ^bb0(%0: i64):
    %1 = "test.consume"(%0) : (i64) -> i64
    "test.sink"(%1) : (i64) -> ()
  }) : () -> ()
}
"""
  }

  "The block arguments of an unconverted operation" should "keep their types" in {
    val rendered = converted(
      RegionWithArgument,
      Seq(i32ToI64),
      Seq(convertNamed("test.consume", "test.sink")),
    )

    // `test.region` declares the signature, and is left alone: the entry block
    // keeps it, and the conversion casts across it instead.
    rendered shouldEqual """builtin.module {
  "test.region"() ({
  ^bb0(%0: i32):
    %1 = "builtin.unrealized_conversion_cast"(%0) : (i32) -> i64
    %2 = "test.consume"(%1) : (i64) -> i64
    "test.sink"(%2) : (i64) -> ()
  }) : () -> ()
}
"""
  }

  "A pattern moving a region onto its replacement" should "not throw" in {
    val module = parseModule("""
"test.region"() ({
  "test.inner"() : () -> ()
}) : () -> ()
""")

    val movesRegion = conversionPattern {
      case op if op.name == "test.region" =>
        UnregisteredOperation("test.lowered")(regions = op.detachedRegions)
    }

    convert(module, Seq.empty, Seq(movesRegion))

    render(module) shouldEqual """builtin.module {
  "test.lowered"() ({
    "test.inner"() : () -> ()
  }) : () -> ()
}
"""
  }

  "Erasing an operation whose results are used" should "throw" in {
    val module = parseModule("""
%0 = "test.produce"() : () -> i32
"test.sink"(%0) : (i32) -> ()
""")

    val erases = conversionPattern {
      case op if op.name == "test.produce" =>
        PatternAction.Erase
    }

    val thrown = intercept[Exception](convert(module, Seq.empty, Seq(erases)))
    thrown.getMessage should include("its results are still used")
  }

  "A pattern returning the wrong number of results" should "throw" in {
    val module = parseModule("""
%0 = "test.produce"() : () -> i32
"test.sink"(%0) : (i32) -> ()
""")

    val wrongArity = conversionPattern {
      case op if op.name == "test.produce" =>
        UnregisteredOperation("test.produce")()
    }

    val thrown =
      intercept[Exception](convert(module, Seq.empty, Seq(wrongArity)))
    thrown.getMessage should include("expected 1 new results but got 0")
  }

  "A cast shared across blocks" should
    "be placed at the definition, dominating both uses" in {
      val module = parseModule("""
"test.region"() ({
^bb0:
  %0 = "test.produce"() : () -> i32
  "test.br"()[^bb1] : () -> ()
^bb1:
  "test.sink"(%0) : (i32) -> ()
}) : () -> ()
""")

      convert(module, Seq(i32ToI64), Seq(convertNamed("test.produce")))

      render(module) shouldEqual """builtin.module {
  "test.region"() ({
    %0 = "test.produce"() : () -> i64
    %1 = "builtin.unrealized_conversion_cast"(%0) : (i64) -> i32
    "test.br"()[^bb0] : () -> ()
  ^bb0:
    "test.sink"(%1) : (i32) -> ()
  }) : () -> ()
}
"""
    }

  "A use laid out before its definition" should
    "be swept after it, in dominance order" in {
      val module = parseModule("""
"test.region"() ({
^bb0:
  "test.br"()[^bb2] : () -> ()
^bb1:
  "test.sink"(%0) : (i32) -> ()
^bb2:
  %0 = "test.produce"() : () -> i32
  "test.br"()[^bb1] : () -> ()
}) : () -> ()
""")

      convert(module, Seq(i32ToI64), Seq(convertNamed("test.produce")))

      render(module) shouldEqual """builtin.module {
  "test.region"() ({
    "test.br"()[^bb0] : () -> ()
  ^bb1:
    "test.sink"(%0) : (i32) -> ()
  ^bb0:
    %1 = "test.produce"() : () -> i64
    %0 = "builtin.unrealized_conversion_cast"(%1) : (i64) -> i32
    "test.br"()[^bb1] : () -> ()
  }) : () -> ()
}
"""
    }

  "A converted branch to a converted block signature" should
    "keep branching to that block" in {
      converted(
        """
"test.region"() ({
^bb0:
  %0 = "test.produce"() : () -> i32
  "test.br"(%0)[^bb1] : (i32) -> ()
^bb1(%a: i32):
  "test.sink"(%a) : (i32) -> ()
}) : () -> ()
""",
        Seq(i32ToI64),
        Seq(
          convertNamed("test.region", "test.produce", "test.sink"),
          conversionPattern {
            case op if op.name == "test.br" =>
              UnregisteredOperation("test.br")(
                operands = adaptor.operands,
                successors = op.successors,
              )
          },
        ),
      ) shouldEqual """builtin.module {
  "test.region"() ({
    %0 = "test.produce"() : () -> i64
    "test.br"(%0)[^bb0] : (i64) -> ()
  ^bb0(%1: i64):
    "test.sink"(%1) : (i64) -> ()
  }) : () -> ()
}
"""
    }

  "An unconverted branch to a converted block signature" should "throw" in {
    val module = parseModule("""
"test.region"() ({
^bb0:
  %0 = "test.produce"() : () -> i32
  "test.br"(%0)[^bb1] : (i32) -> ()
^bb1(%a: i32):
  "test.sink"(%a) : (i32) -> ()
}) : () -> ()
""")

    val thrown = intercept[Exception](
      convert(
        module,
        Seq(i32ToI64),
        Seq(convertNamed("test.region", "test.produce")),
      )
    )
    thrown.getMessage should include(
      "it branches to a block whose signature was converted"
    )
  }

  "Several casts for one definition" should "read in order" in {
    val module = parseModule("""
"test.region"() ({
^bb0(%a: i32, %b: i32, %c: i32):
  "test.sink"(%a, %b, %c) : (i32, i32, i32) -> ()
}) : () -> ()
""")

    convert(module, Seq(i32ToI64), Seq(convertNamed("test.sink")))

    render(module) shouldEqual """builtin.module {
  "test.region"() ({
  ^bb0(%0: i32, %1: i32, %2: i32):
    %3 = "builtin.unrealized_conversion_cast"(%0) : (i32) -> i64
    %4 = "builtin.unrealized_conversion_cast"(%1) : (i32) -> i64
    %5 = "builtin.unrealized_conversion_cast"(%2) : (i32) -> i64
    "test.sink"(%3, %4, %5) : (i64, i64, i64) -> ()
  }) : () -> ()
}
"""
  }

  /*≡==--==≡≡≡≡≡≡≡==--=≡≡*\
  ||   1:N conversions   ||
  \*≡==---==≡≡≡≡≡==---==≡*/

  val i64ToI32s = typeConversion { case I64 => Seq(I32, I32) }
  val indexToNothing = typeConversion { case _: IndexType => Seq() }

  "A block argument converting 1:2" should
    "feed both values to converted users, and a 2:1 cast to others" in {
      converted(
        """
"test.region"() ({
^bb0(%arg: i64):
  "test.consume"(%arg) : (i64) -> ()
  "test.sink"(%arg) : (i64) -> ()
}) : () -> ()
""",
        Seq(i64ToI32s),
        Seq(convertNamed("test.region", "test.consume")),
      ) shouldEqual """builtin.module {
  "test.region"() ({
  ^bb0(%0: i32, %1: i32):
    %2 = "builtin.unrealized_conversion_cast"(%0, %1) : (i32, i32) -> i64
    "test.consume"(%0, %1) : (i32, i32) -> ()
    "test.sink"(%2) : (i64) -> ()
  }) : () -> ()
}
"""
    }

  "A result converting 1:2" should
    "be replaced by both values, and cast back once for all others" in {
      converted(
        """
%0 = "test.produce"() : () -> i64
"test.consume"(%0) : (i64) -> ()
"test.sink"(%0) : (i64) -> ()
"test.other"(%0) : (i64) -> ()
""",
        Seq(i64ToI32s),
        Seq(convertNamed("test.produce", "test.consume")),
      ) shouldEqual """builtin.module {
  %0, %1 = "test.produce"() : () -> (i32, i32)
  %2 = "builtin.unrealized_conversion_cast"(%0, %1) : (i32, i32) -> i64
  "test.consume"(%0, %1) : (i32, i32) -> ()
  "test.sink"(%2) : (i64) -> ()
  "test.other"(%2) : (i64) -> ()
}
"""
    }

  "An unconverted value read by a converted user" should "get a 1:2 cast" in {
    converted(
      """
%0 = "test.produce"() : () -> i64
"test.consume"(%0) : (i64) -> ()
""",
      Seq(i64ToI32s),
      Seq(convertNamed("test.consume")),
    ) shouldEqual """builtin.module {
  %0 = "test.produce"() : () -> i64
  %1, %2 = "builtin.unrealized_conversion_cast"(%0) : (i64) -> (i32, i32)
  "test.consume"(%1, %2) : (i32, i32) -> ()
}
"""
  }

  "A result converting 1:0" should
    "vanish, cast from nothing where it was defined" in {
      converted(
        """
"test.before"() : () -> ()
%0 = "test.produce"() : () -> index
"test.after"() : () -> ()
"test.consume"(%0) : (index) -> ()
"test.sink"(%0) : (index) -> ()
""",
        Seq(indexToNothing),
        Seq(convertNamed("test.produce", "test.consume")),
      ) shouldEqual """builtin.module {
  "test.before"() : () -> ()
  "test.produce"() : () -> ()
  %0 = "builtin.unrealized_conversion_cast"() : () -> index
  "test.after"() : () -> ()
  "test.consume"() : () -> ()
  "test.sink"(%0) : (index) -> ()
}
"""
    }

  "A 1:0 result replaced by nothing at all" should
    "be cast from nothing where its operation was" in {
      converted(
        """
"test.before"() : () -> ()
%0 = "test.produce"() : () -> index
"test.after"() : () -> ()
"test.sink"(%0) : (index) -> ()
""",
        Seq(indexToNothing),
        Seq(conversionPattern {
          case op if op.name == "test.produce" => (Seq(), Seq())
        }),
      ) shouldEqual """builtin.module {
  "test.before"() : () -> ()
  %0 = "builtin.unrealized_conversion_cast"() : () -> index
  "test.after"() : () -> ()
  "test.sink"(%0) : (index) -> ()
}
"""
    }

  "A result replaced by one value repeated" should "map to that value twice" in {
    converted(
      """
%0 = "test.produce"() : () -> i64
"test.consume"(%0) : (i64) -> ()
""",
      Seq(i64ToI32s),
      Seq(
        conversionPattern {
          case op if op.name == "test.produce" =>
            val half = UnregisteredOperation("test.half")(
              results = Seq(Result(I32))
            )
            (half, Seq(half.results.head, half.results.head))
        },
        convertNamed("test.consume"),
      ),
    ) shouldEqual """builtin.module {
  %0 = "test.half"() : () -> i32
  "test.consume"(%0, %0) : (i32, i32) -> ()
}
"""
  }

  "A result replaced 1:1 although its type converts 1:2" should
    "be cast to the converted types for converted users" in {
      converted(
        """
%0 = "test.produce"() : () -> i64
"test.consume"(%0) : (i64) -> ()
""",
        Seq(i64ToI32s),
        Seq(
          conversionPattern {
            case op if op.name == "test.produce" =>
              UnregisteredOperation("test.wide")(results = Seq(Result(I64)))
          },
          convertNamed("test.consume"),
        ),
      ) shouldEqual """builtin.module {
  %0 = "test.wide"() : () -> i64
  %1, %2 = "builtin.unrealized_conversion_cast"(%0) : (i64) -> (i32, i32)
  "test.consume"(%1, %2) : (i32, i32) -> ()
}
"""
    }

  "convertType on a type converting 1:2" should "throw" in {
    val thrown =
      intercept[Exception](TypeConverter(Seq(i64ToI32s)).convertType(I64))
    thrown.getMessage should include("converts to 2 types, not one")
  }

  "The adaptor's single accessor on an operand converting 1:2" should "throw" in {
    val module = parseModule("""
%0 = "test.produce"() : () -> i64
"test.consume"(%0) : (i64) -> ()
""")
    val single = conversionPattern {
      case op if op.name == "test.consume" =>
        UnregisteredOperation("test.consume")(operands = Seq(adaptor(0)))
    }
    val thrown =
      intercept[Exception](convert(module, Seq(i64ToI32s), Seq(single)))
    thrown.getMessage should include("converts to 2 values, not one")
  }
