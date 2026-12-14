import pytest
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, bf16, i8, i32
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.test import TestOp as UnknownOp, TestPureOp as PureOp
from xdsl.ir import Region

from merlin.compiler.normalize.cse import eliminate_common

INPUT = TensorType(bf16, [4])
RESULTS = (TensorType(i8, [4]), TensorType(i32, []))


def _pair(value, site, *, kind=PureOp, types=RESULTS, exponent="-9", **kwargs):
    return kind([value], types, {"exponent": StringAttr(exponent), "m2m.fx_node": StringAttr(site),
                                 "prov.original_sites": ArrayAttr([StringAttr(site)])}, **kwargs)


def test_declared_tensor_cse_preserves_sites_and_result_positions():
    fn = FuncOp("pairs", ([INPUT], RESULTS * 3))
    block = fn.body.block
    ops = [_pair(block.args[0], name) for name in ("a", "b", "c")]
    ret = ReturnOp(*(v for op in ops for v in op.results))
    block.add_ops([*ops, ret])
    assert eliminate_common(fn) == 0
    assert eliminate_common(fn, declared=lambda op: isinstance(op, PureOp)) == 2
    fn.verify()
    assert tuple(ret.operands) == tuple(ops[0].results) * 3
    assert [site.data for site in ops[0].attributes["prov.original_sites"]] == ["a", "b", "c"]


@pytest.mark.parametrize("change", ["input", "exponent", "result", "property", "anchor", "region", "effects", "policy"])
def test_declared_tensor_cse_refusals(change):
    fn = FuncOp("pairs", ([INPUT, INPUT], []))
    block = fn.body.block
    x, y = block.args
    kind = UnknownOp if change == "effects" else PureOp
    a = _pair(x, "a", kind=kind)
    b = _pair(y if change == "input" else x, "b", kind=kind,
              exponent="-8" if change == "exponent" else "-9",
              types=(RESULTS[0], TensorType(i32, [1])) if change == "result" else RESULTS,
              properties={"prop1": StringAttr("other")} if change == "property" else {})
    if change == "policy":
        b.attributes["prov.policy"] = StringAttr("other")
    if change == "anchor":
        for op in (a, b):
            op.attributes["prov.int8_conversion"] = StringAttr("anchor")
    if change == "region":
        for op in (a, b):
            op.add_region(Region())
    block.add_ops([a, b, ReturnOp()])
    assert eliminate_common(fn, declared=lambda op: True) == 0
