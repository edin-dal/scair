package scair.transformations

import scair.dialects.builtin.UnrealizedConversionCastOp
import scair.ir.*

import scala.collection.mutable

//
// ░█████╗░ ░█████╗░ ███╗░░██╗ ██╗░░░██╗ ███████╗ ██████╗░ ░██████╗ ██╗ ░█████╗░ ███╗░░██╗
// ██╔══██╗ ██╔══██╗ ████╗░██║ ██║░░░██║ ██╔════╝ ██╔══██╗ ██╔════╝ ██║ ██╔══██╗ ████╗░██║
// ██║░░╚═╝ ██║░░██║ ██╔██╗██║ ╚██╗░██╔╝ █████╗░░ ██████╔╝ ╚█████╗░ ██║ ██║░░██║ ██╔██╗██║
// ██║░░██╗ ██║░░██║ ██║╚████║ ░╚████╔╝░ ██╔══╝░░ ██╔══██╗ ░╚═══██╗ ██║ ██║░░██║ ██║╚████║
// ╚█████╔╝ ╚█████╔╝ ██║░╚███║ ░░╚██╔╝░░ ███████╗ ██║░░██║ ██████╔╝ ██║ ╚█████╔╝ ██║░╚███║
// ░╚════╝░ ░╚════╝░ ╚═╝░░╚══╝ ░░░╚═╝░░░ ╚══════╝ ╚═╝░░╚═╝ ╚═════╝░ ╚═╝ ░╚════╝░ ╚═╝░░╚══╝
//

/*≡==--==≡≡≡≡≡≡≡==--=≡≡*\
||   Type conversion   ||
\*≡==---==≡≡≡≡≡==---==≡*/

/** Attempts to convert an attribute using the enclosing type converter: to one
  * attribute, or to several (possibly none).
  */
type TypeConversionPattern =
  (Attribute, TypeConverter) => Option[Attribute | Seq[Attribute]]

/** Defines a TypeConversionPattern from a partial function on attributes.
  *
  * The enclosing converter is in scope, so a pattern may call `convertType` on
  * nested attributes:
  * {{{
  * typeConversion { case MemRefType(element, shape) =>
  *   MemRefType(convertType(element), shape)
  * }
  * }}}
  *
  * Returning a `Seq` converts 1:N:
  * {{{
  * typeConversion { case ComplexType(element) => Seq(element, element) }
  * }}}
  */
inline def typeConversion(
    inline partial: TypeConverter ?=> PartialFunction[
      Attribute,
      Attribute | Seq[Attribute],
    ]
): TypeConversionPattern =
  (attr, converter) => partial(using converter).lift(attr)

/** Maps attributes to the attributes they convert to, 1:N.
  *
  * `convertTypes` is total: an attribute no pattern matches converts to itself.
  */
final class TypeConverter(val patterns: Seq[TypeConversionPattern]):

  def convertTypes(attr: Attribute): Seq[Attribute] =
    // Not `getOrElseUpdate`: a pattern may recurse into `convertType` for a
    // nested attribute, and reentering `getOrElseUpdate` is undefined.
    patterns.view.flatMap(pattern => pattern(attr, this)).headOption match
      case Some(single: Attribute)               => Seq(single)
      case Some(many: Seq[Attribute] @unchecked) => many
      case None                                  => Seq(attr)

  /** The one attribute `attr` converts to; throws if it converts 1:N. */
  def convertType(attr: Attribute): Attribute =
    convertTypes(attr) match
      case Seq(single) => single
      case many        =>
        throw new Exception(
          s"Type $attr converts to ${many.length} types, not one; " +
            "use convertTypes."
        )

/** The converter in scope, for use in the body of a conversion pattern. */
def convertType(attr: Attribute)(using converter: TypeConverter): Attribute =
  converter.convertType(attr)

/** The converter in scope, for use in the body of a conversion pattern. */
def convertTypes(attr: Attribute)(using
    converter: TypeConverter
): Seq[Attribute] =
  converter.convertTypes(attr)

/** Whether the converter in scope changes any of `types`: the operation holding
  * them is illegal, in the sense of upstream MLIR's dynamic legality.
  */
def convertsAny(types: Seq[Attribute])(using TypeConverter): Boolean =
  types.exists(typ => convertTypes(typ) != Seq(typ))

/*≡==--==≡≡≡≡≡≡≡≡≡≡≡≡≡==--=≡≡*\
||   Operation conversion   ||
\*≡==---==≡≡≡≡≡≡≡≡≡≡≡==---==≡*/

/** The operands of the matched operation, converted.
  *
  * Invariant: `values(i).map(_.typ) == convertTypes(op.operands(i).typ)`. An
  * operand whose defining operation was itself converted is the converted
  * values; one that was not is bridged by a materialized cast.
  *
  * The operands are materialized on first read, so a pattern that never reads
  * them never causes a cast to be emitted.
  */
final class Adaptor private[transformations] (
    private val materialise: () => Seq[Seq[Value[Attribute]]]
):

  private lazy val groups: Seq[Seq[Value[Attribute]]] = materialise()

  /** The values operand `index` converts to. */
  def values(index: Int): Seq[Value[Attribute]] = groups(index)

  /** The values every operand converts to, in order. */
  lazy val operands: Seq[Value[Attribute]] = groups.flatten

  /** The one value operand `index` converts to, ascribed to the type the
    * operation built from it expects: its type is only known to be the
    * converted one at run time, so, like a derived operation's own accessors,
    * this is unchecked. Throws if the operand converts 1:N.
    */
  def apply[T <: Attribute](index: Int): Operand[T] =
    values(index) match
      case Seq(single) => single.asInstanceOf[Operand[T]]
      case many        =>
        throw new Exception(
          s"Operand $index converts to ${many.length} values, not one; " +
            "use values."
        )

/** The adaptor in scope, for use in the body of a conversion pattern. */
def adaptor(using a: Adaptor): Adaptor = a

/** A [[RewriteResult]] as the driver sees it: `conversionPattern` maps
  * `PatternAction.Abort` to "no conversion", so only `Erase` reaches here.
  */
type ConversionResult = PatternAction.Erase.type | Operation | Seq[Operation] |
  (Operation | Seq[Operation], Value[?] | Seq[Value[?]])

/** Attempts to convert an operation using its converted operands and types. */
type ConversionPattern =
  (Operation, Adaptor, TypeConverter) => Option[ConversionResult]

/** Defines a ConversionPattern from a partial function, with the same return
  * protocol as [[pattern]]:
  *   - `Operation` / `Seq[Operation]`: the operations replacing the matched
  *     one, whose results are those of the last of them
  *   - `(Operation | Seq[Operation], Value[?] | Seq[Value[?]])`: the same, with
  *     the replacing results given explicitly
  *   - `PatternAction.Erase`: drop the matched operation
  *   - `PatternAction.Abort`, or not matching at all: leave the operation to
  *     the next pattern, and to the driver if no pattern converts it
  *
  * The replacing values are flat: a result converting 1:N is replaced by N
  * consecutive values, as `convertTypes` of its type gives them. A list of
  * exactly one value per result is also accepted, whatever the converter says.
  *
  * The converter and the adaptor are in scope:
  * {{{
  * conversionPattern { case op: arith.AddI =>
  *   llvm.Add(adaptor(0), adaptor(1), Result(convertType(op.result.typ)))
  * }
  * }}}
  */
inline def conversionPattern(
    inline partial: (TypeConverter, Adaptor) ?=> PartialFunction[
      Operation,
      RewriteResult,
    ]
): ConversionPattern =
  (op, adaptor, converter) =>
    partial(using converter, adaptor).lift(op) match
      case Some(PatternAction.Abort) => None
      case other => other.asInstanceOf[Option[ConversionResult]]

/*≡==--==≡≡≡≡==--=≡≡*\
||     Driver       ||
\*≡==---==≡≡==---==≡*/

/** A one-shot dialect conversion.
  *
  * Each region is converted in place, block by block: a block whose argument
  * types convert is given fresh arguments of the converted types - one argument
  * may become several, or none - and every operation is swept in turn. An
  * operation is placed in one of three ways:
  *
  *   - converted by a pattern, from the converted operands the adaptor carries;
  *   - left as is, when no pattern converts it and none of its operands was
  *     converted - its results and their uses are left untouched;
  *   - rebuilt, when no pattern converts it but some operand was, with each
  *     such operand cast back to the type it had.
  *
  * Casts are therefore only emitted where converted and unconverted operations
  * meet; a region that converts end to end emits none. A cast is an
  * `unrealized_conversion_cast` from the values a value converted to back to
  * it, N:1, or from an unconverted value to the types it converts to, 1:N.
  *
  * A block is given a converted signature only when the operation holding its
  * region was itself converted, so that a conversion does not rewrite the
  * signature of an operation it leaves alone.
  *
  * Two invariants hold of every materialized cast:
  *
  *   - `adaptor.values(i).map(_.typ) == convertTypes(op.operands(i).typ)`, so a
  *     pattern always builds on operands of the types it converts to, even
  *     where the defining operation was left unconverted.
  *   - a cast is inserted at the definition of the value it converts, not at
  *     its use, so that it dominates every use and can be shared by all of
  *     them.
  *
  * The root operation is not offered to patterns; its regions are converted.
  */
final class ConversionDriver(
    val typeConverter: TypeConverter,
    val patterns: Seq[ConversionPattern],
):

  /** The values a converted value was replaced by, keyed by the value. */
  private val valueMap =
    mutable.Map.empty[Value[Attribute], Seq[Value[Attribute]]]

  /** Blocks given a converted signature. Only holds blocks whose argument types
    * actually changed.
    */
  private val retyped = mutable.HashSet.empty[Block]

  /** Casts materialized, keyed by the original value and the types cast to -
    * its converted types for a pattern, or its own type for an unconverted
    * user.
    */
  private val casts = mutable.Map
    .empty[(Value[Attribute], Seq[Attribute]), Seq[Value[Attribute]]]

  /** Where the next cast for a value a given operation or block defines goes:
    * after the operation held, or at the start of the block held. Without it
    * every cast would go immediately after the definition, so a definition
    * needing several would emit them in reverse.
    *
    * The anchor is kept rather than an `InsertPoint`, which captures its
    * neighbour eagerly and would go stale as the block is swept.
    */
  private val lastCast = mutable.Map.empty[Operation | Block, Operation | Block]

  def convert(root: Operation): Unit =
    root.regions.foreach(convertRegion(_, convertSignatures = false))

  /*≡==--==≡≡≡≡≡≡≡==--=≡≡*\
  ||   Materialization   ||
  \*≡==---==≡≡≡≡≡==---==≡*/

  /** `original`, held as `values`, as values of the `targets` types, casting if
    * they are not already of those types. One cast is shared by every use of a
    * given value at given types.
    */
  private def materialize(
      original: Value[Attribute],
      values: Seq[Value[Attribute]],
      targets: Seq[Attribute],
  ): Seq[Value[Attribute]] =
    if values.map(_.typ) == targets then values
    else
      casts.getOrElseUpdate(
        (original, targets), {
          val cast = UnrealizedConversionCastOp(
            inputs = values,
            outputs = targets.map(Result(_)),
          )
          // Inserted at the definition rather than at the use, so that the
          // cast dominates every use of `original` and all of them can share
          // it. A replaced operation's anchor was recorded when it was erased.
          val owner: Operation | Block = original.owner match
            case Some(owner: Operation) if lastCast.contains(owner) => owner
            case Some(owner: Operation) if owner.containerBlock.isDefined =>
              owner
            case Some(block: Block) => block
            case _                  =>
              // Blocks are swept in depth-first pre-order, which is a linear
              // extension of dominance, and block arguments are mapped before
              // any block is swept. So a value is always defined - and placed -
              // before it is read, unless the input violates dominance.
              throw new Exception(
                s"Cannot convert a value to ${targets.mkString(", ")} " +
                  "before it is defined; the input does not respect dominance."
              )

          lastCast.getOrElse(owner, owner) match
            case op: Operation => RewriteMethods.insertOpsAfter(op, cast)
            case block: Block  =>
              RewriteMethods.insertOpsAt(InsertPoint.atStartOf(block), cast)
          lastCast(owner) = cast

          cast.outputs
        },
      )

  /*≡==--==≡≡≡==--=≡≡*\
  ||     Regions     ||
  \*≡==---==≡==---==≡*/

  /** Sweep `region`.
    *
    * Its blocks are given converted signatures only if the operation holding it
    * was itself converted - an operation no pattern converts keeps the regions
    * it declares, and the values crossing into them keep their types. This is
    * what keeps, say, an arithmetic conversion from rewriting the entry block
    * of a `func.func` whose `function_type` it does not convert.
    */
  private def convertRegion(region: Region, convertSignatures: Boolean): Unit =
    // Convert every signature first, so that a value defined by a block
    // argument is mapped - and a branch to a retyped block is caught - before
    // any block is swept.
    if convertSignatures then region.blocks.foreach(convertSignature)

    // Snapshotted: placing an operation inserts replacements and casts, which
    // are not to be placed themselves.
    for block <- dominanceOrder(region); op <- block.operations.toSeq do
      place(op)

  /** Give `block` one fresh argument per type each argument converts to. */
  private def convertSignature(block: Block): Unit =
    val converted = block.arguments.toSeq.map { arg =>
      val types = typeConverter.convertTypes(arg.typ)
      if types == Seq(arg.typ) then Seq(arg)
      else
        val fresh = types.map { typ =>
          val argument = BlockArgument(typ)
          argument.owner = Some(block)
          argument
        }
        valueMap(arg) = fresh
        fresh
    }
    if block.arguments.lazyZip(converted)
        .exists((arg, fresh) => fresh != Seq(arg))
    then
      block.arguments.clear()
      block.arguments ++= converted.flatten
      retyped += block

  /** The blocks of `region`, entry first, in depth-first pre-order of the CFG
    * their terminators describe - so every block comes after its dominators.
    * Blocks the entry cannot reach are ignored.
    */
  private def dominanceOrder(region: Region): Seq[Block] =
    // The overwhelmingly common region - one straight-line block - needs none
    // of the machinery below.
    if region.blocks.length <= 1 then return region.blocks

    val order = mutable.LinkedHashSet.empty[Block]

    def visit(block: Block): Unit =
      if order.add(block) then
        block.operations.lastOption.foreach(_.successors.foreach(visit))

    visit(region.blocks.head)
    order.toSeq

  /*≡==--==≡≡≡≡≡≡≡==--=≡≡*\
  ||     Operations      ||
  \*≡==---==≡≡≡≡≡==---==≡*/

  private def place(op: Operation): Unit =
    val mapped = op.operands.map(v => valueMap.getOrElse(v, Seq(v)))

    val adaptor = Adaptor(() =>
      op.operands.zip(mapped).map((operand, values) =>
        materialize(operand, values, typeConverter.convertTypes(operand.typ))
      )
    )

    patterns.iterator.flatMap[ConversionResult](_(op, adaptor, typeConverter))
      .nextOption() match
      case Some(result) => placeConverted(op, result)
      case None         => placeUnconverted(op, mapped)

  private def placeConverted(op: Operation, result: ConversionResult): Unit =

    // A pattern erasing an operation whose results are still used throws:
    // there is no replacement to map those results to.
    //
    //   %0 = foo.a : index
    //   foo.b(%0)          // no pattern; still uses %0
    if result == PatternAction.Erase && op.results.exists(_.uses.nonEmpty) then
      throw new Exception(
        s"Cannot erase '${op.name}': its results are still used."
      )

    val (newOps, newResults) = result match
      case PatternAction.Erase => (Seq.empty, Seq.empty)
      case replacement         =>
        val (ops, results) = asReplacement(replacement)
        (ops, results.getOrElse(ops.lastOption.toSeq.flatMap(_.results)))

    // The replacing values are split by the number of types each result
    // converts to; a pattern returning a count matching neither that nor one
    // value per result throws.
    val arities = op.results.map(r => typeConverter.convertTypes(r.typ).length)
    val replacements =
      if newResults.length == arities.sum then
        val starts = arities.scanLeft(0)(_ + _)
        arities.indices.map(i => newResults.slice(starts(i), starts(i + 1)))
      else if newResults.length == op.results.length then newResults.map(Seq(_))
      else
        throw new Exception(
          s"Converting '${op.name}' expected ${arities.sum} new results " +
            s"but got ${newResults.length}"
        )

    val block = op.containerBlock.get
    block.insertOpsBefore(op, newOps)
    valueMap ++= op.results.zip(replacements)

    // Casts back to the replaced results go where the operation was: after the
    // last replacement, or after whatever precedes it. A result replaced 1:0
    // has no other definition to anchor on.
    lastCast(op) = op.prev.getOrElse(block)

    // Erased unsafely: the replaced results outlive the operation defining them
    // as keys of `valueMap`, and as operands of the operations not yet swept.
    // `Owner.unapply` on one of them yields a detached operation.
    block.eraseOp(op, safeErase = false)

    newOps
      .foreach(_.regions.foreach(convertRegion(_, convertSignatures = true)))

  private def placeUnconverted(
      op: Operation,
      mapped: Seq[Seq[Value[Attribute]]],
  ): Unit =
    // Unsupported: an unconverted operation branching to a retyped block.
    //
    //   ^entry:
    //     cf.br ^bb1(%i : index)   // no pattern for cf.br
    //   ^bb1(%a : index):          // signature converted to (%a : i64)
    //
    // `%i` has to be converted *to* i64, where an ordinary operand of an
    // unconverted operation is converted *back to* index. `Operation.operands`
    // is flat, with no successor operand segmentation, so the two cannot be
    // told apart. TODO: close this in the IR - a successorOperands accessor
    // beside `Operation.successors`, which clair already models distinctly -
    // rather than by working around the throw here.
    if op.successors.exists(retyped) then
      throw new Exception(
        s"Cannot convert '${op.name}': it branches to a block whose signature " +
          "was converted, and successor operands cannot be identified."
      )

    val placed =
      if op.operands.lazyZip(mapped).forall((operand, values) =>
          values.length == 1 && (values.head eq operand)
        )
      then op
      else
        val operands = op.operands.lazyZip(mapped).map((operand, values) =>
          materialize(operand, values, Seq(operand.typ)).head
        )
        // `results = op.results` keeps the results, and therefore their uses,
        // identical - so nothing has to be mapped for them.
        val placed = op.updated(operands = operands, results = op.results)
        val block = op.containerBlock.get
        block.insertOpBefore(op, placed)
        block.detachOp(op)
        placed

    placed.regions.foreach(convertRegion(_, convertSignatures = false))
