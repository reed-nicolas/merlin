"""A spec-bound pure op retains ordered results through outlining and slicing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def, traits_def
from xdsl.traits import Pure

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, authored
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa import policy
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.forms import forms_of
from merlin.runtime.device_image import _image_mappings
from merlin.verification.reference import ReferenceError
from merlin.verification.tile import evaluator


@irdl_op_definition
class Pair(IRDLOperation):
    name = "example.pair"
    arg = operand_def()
    first = result_def()
    second = result_def()
    traits = traits_def(Pure())

    def evaluate_contract(self, value):
        return [value, value.max(axis=-1, keepdims=True)]


def example():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    instruction = design.isa["instructions"][0]["id"]
    spec = {"operation": Pair.name, "input": "i32", "results": [["i32", 0], ["i32", 1]],
            "attributes": {"rule": "signed"}, "instructions": [instruction]}
    design = replace(design, software=dict(design.software, authored_mappings={"pair": spec}))
    tensor = builtin.TensorType(builtin.i32, (4, 8))
    reduced = builtin.TensorType(builtin.i32, (4, 1))
    block = Block(arg_types=[tensor])
    pair = Pair.create(operands=block.args, result_types=[tensor, reduced],
                       attributes={"rule": builtin.StringAttr("signed")})
    block.add_ops([pair, func.ReturnOp(*pair.results)])
    module = builtin.ModuleOp([func.FuncOp("forward", ([tensor], [tensor, reduced]), Region(block))])
    outlined.stamp(module, authored.materialize(module, [design]))
    return module, design


def test_authored_evaluator_policy_and_image(monkeypatch):
    module, design = example()
    dispatch, = outlined.dispatches(module)
    op = dispatch.block.first_op
    evaluate = evaluator([design])
    x = np.arange(32, dtype=np.int32).reshape(4, 8)
    first, second = evaluate(op, {id(op.arg): x})
    np.testing.assert_array_equal(first, x)
    np.testing.assert_array_equal(second, x[:, -1:])
    with pytest.raises(ReferenceError, match="outside its contract"):
        evaluate(op, {id(op.arg): x.astype(np.int64)})

    assert _image_mappings({"mapping": "pair"}, design) == ("pair",)
    instruction = design.isa["instructions"][0]
    assert policy.instruction_uses(design, "pair") == {instruction["id"]: ["software.authored_mappings.pair"]}
    monkeypatch.setitem(instruction, "compiler_use", {"policy": "forbidden", "reason": "test policy"})
    with pytest.raises(policy.ForbiddenInstruction, match="test policy"):
        evaluate(op, {id(op.arg): x})

def test_two_results_survive_the_image_graph():
    module, design = example()
    text = ir.print_generic(module)
    assert forms_of(text)[0]["form"] == "dispatch_authored"
    program = PlacedProgram(text, design)
    _, slices, hosts = program.image_graph({(0,): "pair"})
    assert not hosts
    placed, = PlacedProgram(slices["pair"], design).dispatches
    assert placed.is_authored and len(placed.call.results) == 2
    assert placed.mapping == "pair"


@pytest.mark.parametrize("fault", ["literal", "mapping", "shape", "order", "extra"])
def test_authored_body_is_exact(fault):
    module, design = example()
    dispatch, = outlined.dispatches(module)
    op = dispatch.block.first_op
    if fault == "literal":
        op.attributes["rule"] = builtin.StringAttr("other")
    elif fault == "mapping":
        design = replace(design, software=dict(design.software, authored_mappings={}))
    elif fault == "shape":
        design.software["authored_mappings"]["pair"]["results"][1][1] = 0
        outlined.stamp(module, {design.name: design.sha256})
    elif fault == "order":
        dispatch.block.last_op.operands = op.results[::-1]
    else:
        dispatch.block.insert_op_before(op.clone(), op)
    with pytest.raises(InterfaceError):
        outlined.verify(module, [design])
