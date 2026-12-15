"""A private cast can recover the finite words supplied by a mapped producer."""

from types import SimpleNamespace
from xdsl.dialects.arith import NegfOp
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr
from xdsl.ir.affine import AffineMap

from merlin.compiler.discovery import finite_bf16_readouts
from merlin.compiler.frontend import ir
from merlin.compiler.placement.automatic import apply_patterns


def test_private_readout():
    module = ir.parse("""
    builtin.module {
      func.func @forward(%arg: tensor<2x3xbf16>) -> tensor<2x3xbf16> {
        %p = arith.extf %arg : tensor<2x3xbf16> to tensor<2x3xf32>
        %e = tensor.empty() : tensor<2x3xbf16>
        %r = linalg.generic {
          indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
          iterator_types = ["parallel", "parallel"]
        } ins(%p : tensor<2x3xf32>) outs(%e : tensor<2x3xbf16>) {
          ^bb0(%x: f32, %y: bf16):
          %z = arith.truncf %x : f32 to bf16
          linalg.yield %z : bf16
        } -> tensor<2x3xbf16>
        func.return %r : tensor<2x3xbf16>
      }
    }
    """)
    module.verify()
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    producer, empty, cast, ret = ops
    result = {"readout": {"dtype": "bf16.raw", "bits": 16}, "application": {"dtype": "fp32.raw", "bits": 32}}
    rule = {"result": "fp32.raw", "rule": "preserve BF16 bits in FP32 bits 31:16"}
    contracts = {"bf16_readout": rule}
    design = SimpleNamespace(name="unit", sha256="a" * 64, software={"mappings": {"product": {"result": result}}},
                             numerics={"policy": {"conversion_contract": contracts}})

    def candidates(source=producer.results[0], prefix=(), conversion="bf16-to-f32-raw-shift-v1"):
        return list(finite_bf16_readouts(design, "product", list(block.ops),
                                        {producer: (prefix, conversion)}, {cast: source}))

    regions = candidates()
    assert len(regions) == 1
    kept, placement = apply_patterns(block, design, regions, {"prefer": ["readout"]})
    assert kept == [(2, cast), (3, ret)]
    chosen, = placement.search["selected"]
    row, = (r for r in placement.search["alternatives"] if r["id"] == chosen)
    assert row["inputs"] == ["arg:0"] and row["outputs"] == ["op:2:0"]
    assert apply_patterns(block, design, regions, {})[0] == list(enumerate(ops))
    assert not candidates(block.args[0])
    original = cast.indexing_maps
    cast.properties["indexing_maps"] = ArrayAttr([original.data[0], AffineMapAttr(AffineMap.transpose_map())])
    assert not candidates()
    cast.properties["indexing_maps"] = original
    assert not candidates(conversion="other")
    contracts.clear()
    assert not candidates()
    contracts["bf16_readout"] = dict(rule, rule="flush subnormals")
    assert not candidates()
    contracts["bf16_readout"] = rule
    result["application"]["bits"] = 16
    assert not candidates()
    result["application"]["bits"] = 32

    prefix = NegfOp(block.args[0])
    block.insert_op_before(prefix, producer)
    producer.operands = (prefix.result,)

    assert len(candidates(prefix=(prefix,))) == 1
    block.insert_op_before(NegfOp(prefix.result), empty)
    module.verify()
    ops = list(block.ops)
    shared = candidates(prefix=(prefix,))
    assert not shared
    assert apply_patterns(block, design, shared, {"prefer": ["readout"]})[0] == list(enumerate(ops))

    block.insert_op_before(NegfOp(producer.results[0]), empty)
    assert not candidates()
