package scair.dialects.func

import scair.dialects.builtin.*
import scair.ir.*
import scair.transformations.*

// Structural type conversions, after upstream's `FuncConversions.cpp`. Each only
// matches an operation whose types the converter changes.

/** Converts the signature of a function, and the entry block arguments with it.
  */
val ConvertFuncSignature = conversionPattern {
  case op: Func
      if convertsAny(
        op.function_type.inputs.data ++ op.function_type.outputs
      ) =>
    op.updated(properties =
      op.properties.updated(
        "function_type",
        FunctionType(
          op.function_type.inputs.data.flatMap(convertTypes),
          op.function_type.outputs.data.flatMap(convertTypes),
        ),
      )
    )
}

/** Flattens the operands and results of a call or a return. */
val ConvertCallReturn = conversionPattern {
  case op @ (_: Call | _: Return)
      if convertsAny(op.operands.map(_.typ) ++ op.results.map(_.typ)) =>
    op.updated(
      operands = adaptor.operands,
      results = op.results.flatMap(r => convertTypes(r.typ)).map(Result(_)),
    )
}

val funcStructuralConversions: Seq[ConversionPattern] =
  Seq(ConvertFuncSignature, ConvertCallReturn)
