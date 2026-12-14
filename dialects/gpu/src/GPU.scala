package scair.dialects.gpu

import fastparse.*
import scair.clair.*
import scair.dialects.builtin.*
import scair.ir.*
import scair.parse.*
import scair.print.Printer

//
// ░██████╗░ ██████╗░ ██╗░░░██╗
// ██╔════╝░ ██╔══██╗ ██║░░░██║
// ██║░░██╗░ ██████╔╝ ██║░░░██║
// ██║░░╚██╗ ██╔═══╝░ ██║░░░██║
// ╚██████╔╝ ██║░░░░░ ╚██████╔╝
// ░╚═════╝░ ╚═╝░░░░░ ░╚═════╝░
//

enum AddressSpace(spelling: String)
    extends EnumAttr("gpu.address_space", spelling):
  case Global extends AddressSpace("global")
  case Workgroup extends AddressSpace("workgroup")
  case Private extends AddressSpace("private")

enum BarrierScope(spelling: String)
    extends EnumAttr("gpu.barrier_scope", spelling):
  case Subgroup extends BarrierScope("subgroup")
  case Workgroup extends BarrierScope("workgroup")
  case Cluster extends BarrierScope("cluster")

enum Dimension(spelling: String)
    extends EnumAttr("gpu.dim", spelling)
    with OpaqueSyntaxAttribute:
  case X extends Dimension("x")
  case Y extends Dimension("y")
  case Z extends Dimension("z")

  override def printParameters(p: Printer): Unit = p.print(" ", caseName)

enum ShuffleMode(spelling: String)
    extends EnumAttr("gpu.shuffle_mode", spelling)
    with OpaqueSyntaxAttribute:
  case Xor extends ShuffleMode("xor")
  case Up extends ShuffleMode("up")
  case Down extends ShuffleMode("down")
  case Idx extends ShuffleMode("idx")

  override def printParameters(p: Printer): Unit = p.print(" ", caseName)

// Only a parameter of `#gpu.object`, spelled as a keyword there.
enum CompilationTarget(spelling: String)
    extends EnumAttr("gpu.compilation_target", spelling):
  case Offload extends CompilationTarget("offload")
  case Assembly extends CompilationTarget("assembly")
  case Binary extends CompilationTarget("bin")
  case Fatbin extends CompilationTarget("fatbin")

// TODO: the `kernels` parameter, a `#gpu.kernel_table`, is not supported.
case class ObjectAttr(
    target: Attribute,
    format: CompilationTarget = CompilationTarget.Fatbin,
    `object`: StringData,
    properties: Option[DictionaryAttr] = None,
) extends ParametrizedAttribute:
  override def name = "gpu.object"
  override def parameters = Seq(target, format, `object`) ++ properties

  override def printBody(p: Printer): Unit =
    p.print(target, ", ")
    properties.foreach(p.print("properties = ", _, ", "))
    if format != CompilationTarget.Fatbin then p.print(format.caseName, " = ")
    p.print(`object`)

given AttributeCompanion[ObjectAttr]:
  override def name = "gpu.object"

  override def parseBody[$: P](using Parser): P[ObjectAttr] =
    P(
      attributeP ~ "," ~ ("properties" ~ "=" ~ dictionaryAttributeP ~ ",").? ~
        (bareIdP ~ "=").? ~ stringLiteralP
    ).flatMap { (target, properties, format, obj) =>
      format.map(f => CompilationTarget.values.find(_.caseName == f)) match
        case Some(None) => Fail("unknown GPU object format")
        case f          =>
          Pass(
            ObjectAttr(
              target,
              f.flatten.getOrElse(CompilationTarget.Fatbin),
              StringData(obj),
              properties,
            )
          )
    }

case class SelectObjectAttr(target: Option[Attribute] = None)
    extends ParametrizedAttribute:
  override def name = "gpu.select_object"
  override def parameters = target.toSeq

given AttributeCompanion[SelectObjectAttr]:
  override def name = "gpu.select_object"

  override def parse[$: P](using Parser): P[SelectObjectAttr] =
    P(("<" ~ parseBody ~ ">").orElse(SelectObjectAttr()))

  override def parseBody[$: P](using Parser): P[SelectObjectAttr] =
    attributeP.map(target => SelectObjectAttr(Some(target)))

case class AsyncTokenType()
    extends DerivedAttribute["gpu.async.token"]
    with TypeAttribute derives AttrDefs

case class Launch(
    asyncDependencies: Seq[Operand[AsyncTokenType]] = Seq.empty,
    gridSizeX: Operand[IndexType],
    gridSizeY: Operand[IndexType],
    gridSizeZ: Operand[IndexType],
    blockSizeX: Operand[IndexType],
    blockSizeY: Operand[IndexType],
    blockSizeZ: Operand[IndexType],
    clusterSizeX: Option[Operand[IndexType]] = None,
    clusterSizeY: Option[Operand[IndexType]] = None,
    clusterSizeZ: Option[Operand[IndexType]] = None,
    dynamicSharedMemorySize: Option[Operand[IntegerType]] = None,
    cooperative: Option[UnitAttr] = None,
    module: Option[SymbolRefAttr] = None,
    function: Option[SymbolRefAttr] = None,
    workgroup_attributions: Option[IntegerAttr] = None,
    asyncToken: Option[Result[AsyncTokenType]] = None,
    body: Region,
) extends DerivedOperation["gpu.launch"]
    with RecursiveMemoryEffects derives OpDefs

case class ThreadId(
    dimension: Dimension,
    upper_bound: Option[IntegerAttr] = None,
    result: Result[IndexType],
) extends DerivedOperation["gpu.thread_id"]
    with Pure derives OpDefs

// TODO: verify that value and shuffleResult types match
case class Shuffle(
    value: Operand[IntegerType | FloatType | VectorType],
    offset: Operand[IntegerType],
    width: Operand[IntegerType],
    mode: ShuffleMode,
    shuffleResult: Result[IntegerType | FloatType | VectorType],
    valid: Result[IntegerType],
) extends DerivedOperation["gpu.shuffle"]
    with Pure derives OpDefs

case class LaunchFunc(
    asyncDependencies: Seq[Operand[AsyncTokenType]] = Seq.empty,
    kernel: SymbolRefAttr,
    gridSizeX: Operand[IndexType | IntegerType],
    gridSizeY: Operand[IndexType | IntegerType],
    gridSizeZ: Operand[IndexType | IntegerType],
    blockSizeX: Operand[IndexType | IntegerType],
    blockSizeY: Operand[IndexType | IntegerType],
    blockSizeZ: Operand[IndexType | IntegerType],
    clusterSizeX: Option[Operand[IndexType | IntegerType]] = None,
    clusterSizeY: Option[Operand[IndexType | IntegerType]] = None,
    clusterSizeZ: Option[Operand[IndexType | IntegerType]] = None,
    dynamicSharedMemorySize: Option[Operand[IntegerType]] = None,
    cooperative: Option[UnitAttr] = None,
    kernelOperands: Seq[Operand[Attribute]] = Seq.empty,
    asyncObject: Option[Operand[Attribute]] = None,
    asyncToken: Option[Result[AsyncTokenType]] = None,
) extends DerivedOperation["gpu.launch_func"] derives OpDefs

case class Binary(
    sym_name: StringData,
    offloadingHandler: Option[Attribute] = None,
    objects: ArrayAttribute[ObjectAttr],
) extends DerivedOperation["gpu.binary"]
    with Symbol derives OpDefs

case class Terminator()
    extends DerivedOperation["gpu.terminator"]
    with AssemblyFormat["attr-dict"]
    with Pure
    with IsTerminator derives OpDefs

case class Barrier(
    scope: BarrierScope = BarrierScope.Workgroup
) extends DerivedOperation["gpu.barrier"] derives OpDefs

case class Alloc(
    asyncDependencies: Seq[Operand[AsyncTokenType]] = Seq.empty,
    dynamicSizes: Seq[Operand[IndexType]] = Seq.empty,
    symbolOperands: Seq[Operand[IndexType]] = Seq.empty,
    hostShared: Option[UnitAttr] = None,
    memref: Result[MemrefType],
    asyncToken: Option[Result[AsyncTokenType]] = None,
) extends DerivedOperation["gpu.alloc"] derives OpDefs

case class Dealloc(
    asyncDependencies: Seq[Operand[AsyncTokenType]] = Seq.empty,
    memref: Operand[MemrefType],
    asyncToken: Option[Result[AsyncTokenType]] = None,
) extends DerivedOperation["gpu.dealloc"] derives OpDefs

val GPUDialect = summonDialect[
  (
      AsyncTokenType,
      AddressSpace,
      BarrierScope,
      Dimension,
      ShuffleMode,
      ObjectAttr,
      SelectObjectAttr,
  ),
  (
      Launch,
      LaunchFunc,
      ThreadId,
      Shuffle,
      Binary,
      Terminator,
      Barrier,
      Alloc,
      Dealloc,
  ),
]
