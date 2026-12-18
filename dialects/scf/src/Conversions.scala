package scair.dialects.scf

import scair.ir.*
import scair.transformations.*

/** Structural type conversion of control flow, after upstream's
  * `StructuralTypeConversions.cpp`: operands and results are flattened, and the
  * driver converts the moved regions' block arguments.
  */
val scfStructuralConversions: Seq[ConversionPattern] = Seq(conversionPattern {
  case op @ (_: ForOp | _: IfOp | _: WhileOp | _: IndexSwitchOp | _: Condition |
      _: YieldOp)
      if convertsAny(op.operands.map(_.typ) ++ op.results.map(_.typ)) =>
    op.updated(
      operands = adaptor.operands,
      results = op.results.flatMap(r => convertTypes(r.typ)).map(Result(_)),
    )
})
