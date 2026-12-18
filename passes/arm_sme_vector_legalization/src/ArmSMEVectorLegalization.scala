package scair.passes.arm_sme_vector_legalization

import scair.dialects.arith
import scair.dialects.builtin.*
import scair.dialects.func.funcStructuralConversions
import scair.dialects.scf.scfStructuralConversions
import scair.ir.*
import scair.transformations.*

// After upstream's `-arm-sme-vector-legalization`, restricted to the types and
// operations scair can represent. Its greedy preprocessing patterns and the
// decompositions of the operations scair lacks (`vector.outerproduct`,
// `vector.transfer_*`) are left out.

/** The elements of the slice of an SME tile of `element`, if it is one. */
private def tileSliceElts(element: Attribute): Option[Int] =
  (element match
    case IntegerType(IntData(width), _)
        if Seq[BigInt](8, 16, 32, 64, 128).contains(width) =>
      Some(width.toInt)
    case _: Float16Type | _: BFloat16Type => Some(16)
    case _: Float32Type                   => Some(32)
    case _: Float64Type                   => Some(64)
    case _: Float128Type                  => Some(128)
    case _                                => None
  ).map(128 / _)

/** A 2D scalable vector holding several SME tiles: its tile type and count. */
private object MultiTile:

  def unapply(vector: VectorType): Option[(VectorType, Int)] =
    for
      size <- tileSliceElts(vector.elementType)
      if vector.shape.length == 2 && vector.scalableDims.forall(_.data != 0)
      Seq(rows, cols) = vector.shape.map(_.data)
      if (rows > size || cols > size) && rows % size == 0 && cols % size == 0
    yield (
      VectorType(
        vector.elementType,
        Seq(IntData(size), IntData(size)),
        Seq(IntData(1), IntData(1)),
      ),
      ((rows * cols) / (size * size)).toInt,
    )

private val SplitMultiTile = typeConversion { case MultiTile(tile, count) =>
  Seq.fill(count)(tile)
}

/** Replaces a splat constant by one constant of a tile, used for every tile. */
private val DecomposeSplat = conversionPattern { case op: arith.Constant =>
  def split(splat: Attribute, tile: VectorType, count: Int) =
    val constant = arith.Constant(splat, Result(tile))
    (constant, Seq.fill(count)(constant.result))
  (op.result.typ, op.value) match
    case (
          MultiTile(tile, count),
          DenseIntElementsAttr(_, data @ ArrayAttribute(_)),
        ) =>
      split(DenseIntElementsAttr(tile, data), tile, count)
    case (
          MultiTile(tile, count),
          DenseFPElementsAttr(_, data @ ArrayAttribute(_)),
        ) =>
      split(DenseFPElementsAttr(tile, data), tile, count)
    case _ => PatternAction.Abort
}

// Splits vectors spanning several SME tiles into tile-sized vectors.
// Example: `vector<[8]x[8]xf32>` -> four `vector<[4]x[4]xf32>`.
final case class ArmSMEVectorLegalization()
    extends ConversionPass
    with PassName["arm-sme-vector-legalization"] derives PassCompanion:
  override val typeConverter: TypeConverter = TypeConverter(Seq(SplitMultiTile))

  override val patterns: Seq[ConversionPattern] =
    DecomposeSplat +: (funcStructuralConversions ++ scfStructuralConversions)
