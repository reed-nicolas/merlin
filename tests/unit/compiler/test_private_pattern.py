from types import SimpleNamespace

import pytest
from xdsl.dialects import arith

from merlin.compiler.frontend import ir
from merlin.compiler.placement import PlacementError
from merlin.compiler.placement.automatic import apply_patterns
from merlin.compiler.placement.pattern import match_pattern


def test_shared_input_and_private_edges():
    module = ir.parse("""builtin.module {
      func.func @forward(%x: i32, %y: i32) -> i32 {
        %a = arith.addi %x, %y : i32
        %b = arith.subi %x, %y : i32
        %c = arith.muli %a, %b : i32
        func.return %c : i32
      }
    }""")
    block = ir.entry_function(module).body.block
    x, y = block.args
    left, right, root, end = block.ops
    pattern = (("a", "arith.addi", ("x", "y")), ("b", "arith.subi", ("x", "y")),
               ("exit", "arith.muli", ("a", "b")))
    assert match_pattern(root, pattern) == {"a": left, "b": right, "exit": root}
    right.operands = (y, x)
    assert match_pattern(root, pattern) is None
    right.operands = (x, y)
    design = SimpleNamespace(name="test", sha256="0" * 64)
    groups = [{"ops": [0, 1, 2], "parameters": {"window": True}}]
    policy = {"prefer": ["window"]}
    indexed, placement = apply_patterns(block, design, groups, policy)
    assert indexed == [(2, root), (3, end)]
    assert placement.regions == [(design.name, groups[0], ["op0", "op1", "op2"])]
    assert not apply_patterns(block, design, groups, {})[1].regions
    block.insert_op_before(arith.AddiOp(left, x), end)
    assert match_pattern(root, pattern) is not None
    with pytest.raises(PlacementError, match="private"):
        apply_patterns(block, design, groups, policy)
    assert not apply_patterns(block, design, groups, policy, skip_shared=True)[1].regions
