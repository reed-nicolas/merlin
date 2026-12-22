"""Equal long texts are read once, and no caller can reach the module of another."""

import pytest
from xdsl.dialects import builtin, memref
from xdsl.ir import Dialect

from merlin.compiler.frontend import ir

SOURCE = """
builtin.module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %sum = arith.addf %a, %b : tensor<4xf32>
    %twice = arith.addf %sum, %sum {site = "twice"} : tensor<4xf32>
    %other = "quant_ext.keep"(%twice) ({
    ^bb0(%x: f32):
      "quant_ext.yield"(%x) : (f32) -> ()
    }) : (tensor<4xf32>) -> tensor<4xf32>
    func.return %other : tensor<4xf32>
  }
}
"""


@pytest.fixture
def reads(monkeypatch):
    texts, read = [], ir.parse_module
    monkeypatch.setattr(ir, "_KEPT", {})
    monkeypatch.setattr(ir, "parse_module", lambda context, text: texts.append(text) or read(context, text))
    return texts


def test_a_change_to_one_copy_does_not_reach_the_next(reads):
    text = ir.print_generic(ir.parse(SOURCE))
    for _ in range(3):  # the first caller too gets a copy
        module = ir.parse(text)
        assert ir.print_generic(module) == text
        module.verify()
        function = ir.entry_function(module)
        total, twice, other, end = function.body.block.ops
        total.operands[1] = function.body.block.args[0]
        twice.attributes["site"] = builtin.StringAttr("changed")
        function.attributes["added"] = builtin.UnitAttr()
        function.body.block.args[0].name_hint = "renamed"
        end.operands[0] = twice.results[0]
        other.detach()
        other.erase()
        assert ir.print_generic(module) != text
    assert reads == [SOURCE, text]


def test_only_the_last_two_texts_are_kept(reads):
    first, second, third = (SOURCE.replace("main", name) for name in ("first", "second", "third"))
    for text in (first, second, first, third, first, second):
        ir.parse(text)
    assert reads == [first, second, third, second]


def test_a_part_does_not_displace_the_whole(reads):
    part = "builtin.module {}"
    for text in (part, SOURCE, part, part, SOURCE):
        module = ir.parse(text)
        module.attributes["changed"] = builtin.UnitAttr()
    assert reads == [part, SOURCE, part]
    assert "changed" not in ir.parse(part).attributes


def test_dialects_of_one_name_are_told_apart(reads):
    text = """
    func.func @main(%m: memref<4xf32>) {
      "memref.dealloc"(%m) : (memref<4xf32>) -> ()
      func.return
    }
    """
    fewer = Dialect("memref", [op for op in memref.MemRef.operations if op is not memref.DeallocOp],
                    list(memref.MemRef.attributes))
    names = [next(iter(ir.entry_function(ir.parse(text, dialects=(dialect,))).body.block.ops)).name
             for dialect in (memref.MemRef, fewer, memref.MemRef)]
    assert names == ["memref.dealloc", "builtin.unregistered", "memref.dealloc"]
    assert len(reads) == 2
