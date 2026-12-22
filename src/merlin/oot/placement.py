"""Verified placed MLIR for out-of-tree lowering and host/device linkage."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.contracts import Design
from merlin.runtime.device_calls import bind_dispatch, bind_group as bind_group_calls
from merlin.runtime.graph import assemble_regions
from merlin.runtime.host_phase import outline_host


class PlacedProgram:
    """Read target-verified dispatches and bind the ones the backend lowers.

    Indices always refer to the original entry's lexical dispatch sequence.
    Backend code owns routine emission and any ABI layout adapters.
    """

    def __init__(self, source: str, design: Design | Sequence[Design], *, dialects=(), schedule: str | None = None):
        self.module = ir.parse(source, dialects=dialects)
        designs = [design] if isinstance(design, Design) else design
        outlined.verify(self.module, designs)
        self._independent_units = {d.name for d in designs
                                   if d.software["programming"].get("independent_dispatches") is True}
        self.schedule = (program.build(self.module, verified=True) if schedule is None
                         else program.read(schedule, self.module, verified=True))
        self.dispatches = tuple(outlined.dispatches(self.module))
        self._calls = Counter(row.function for row in self.dispatches)
        self._bound: set[int] = set()
        self._bindings: dict[str, str] = {}

    def _release(self, function):
        """Erase a definition once its last call is bound."""
        self._calls[function] -= 1
        if not self._calls[function]:
            Rewriter.erase_op(function)

    def bind(self, index: int, symbol: str, *, arguments=None, result_types=None, restore=None) -> None:
        """Replace one outlined call with a typed bare-pointer device call."""
        if index < 0 or index >= len(self.dispatches) or index in self._bound:
            raise ValueError(f"expected an unbound placed dispatch index, got {index}")
        dispatch = self.dispatches[index]
        contract = self._contract(index, dispatch)
        bind_dispatch(self.module, ir.entry_function(self.module), dispatch.call, symbol, contract=contract,
                      arguments=arguments, result_types=result_types, restore=restore)
        self._release(dispatch.function)
        self._bound.add(index)
        if contract["command_proof"]:
            self._bindings[str(index)] = symbol

    def host_graph(self) -> tuple[str, dict[str, str]]:
        """Return host MLIR and the singleton special-dispatch bindings for compile.json."""
        if len(self._bound) != len(self.dispatches):
            raise ValueError("every placed dispatch needs a device call in the host graph")
        return ir.print_generic(self.module), dict(self._bindings)

    def bind_group(self, indices: Sequence[int], symbol: str) -> program.DispatchGroup:
        """Materialize one opted-in same-unit call with checked input and output ports."""
        checked = program.group(self.schedule, indices)
        if self._bound.intersection(checked.indices):
            raise ValueError("a dispatch group cannot include already materialized dispatches")
        rows = [self.dispatches[index] for index in checked.indices]
        for row in rows:
            if row.schedule or row.retained_operand:
                raise ValueError("grouped calls do not support specialized layout or residency adapters")
            if not (row.is_elementwise or row.is_tile) and any(product.operands != (0, 1) or product.bias is not None
                                                               for product in row.projections()):
                raise ValueError("grouped calls require original dense argument layouts and no implicit adaptation")
        bind_group_calls(self.module, ir.entry_function(self.module), [row.call for row in rows], symbol)
        for row in rows:
            self._release(row.function)
        self._bound.update(checked.indices)
        return checked

    def image_ports(self, rows):
        """Return external operands and escaping results in the unit's image ABI order."""
        return _image_ports(rows, independent=rows[0].unit in self._independent_units)

    def image_graph(self, selection: Mapping[tuple[int, ...], str]) -> tuple[str, dict[str, str], dict[str, str]]:
        """Return a typed call graph, its placed image slices, and its outlined host regions.

        By default each symbol covers one dispatch or a connected group.
        Units declaring independent_dispatches can share an image across
        chains and use one port per input. Slices keep the tensor types and port
        order for ``link_runtime_calls``. Host spans keep their graph ABI.
        """
        if self._bound or self.module.attributes.get(outlined.REUSE, builtin.ArrayAttr([])).data:
            raise ValueError("an image graph requires an unbound program with materialized residency")
        ordered = sorted(selection.items())
        symbols = [symbol for _, symbol in ordered]
        if ([index for indices, _ in ordered for index in indices] != list(range(len(self.dispatches)))
                or len(set(symbols)) != len(symbols)):
            raise ValueError("an image graph requires distinct symbols covering each dispatch once")
        plan = self.schedule.record()
        for indices, _ in ordered:
            if len(indices) > 1:
                unit = self.dispatches[indices[0]].unit
                program.group(self.schedule, indices, independent=unit in self._independent_units, plan=plan)
        module = self.module.clone()
        entry = ir.entry_function(module)
        block = entry.body.block
        rows = outlined.dispatches(module)
        if any(row.call.parent is not block for row in rows):
            raise ValueError("an image graph requires every dispatch in the entry block")
        taken = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
        if taken.intersection(symbols):
            raise ValueError("image symbols must be fresh")
        declarations, slices, hosts, devices = [], {}, {}, set()

        def call(symbol, inputs, outputs, before):
            types = [value.type for value in inputs], [value.type for value in outputs]
            declarations.append(func.FuncOp.external(symbol, *types))
            site = func.CallOp(symbol, inputs, types[1])
            Rewriter.insert_op(site, InsertPoint.before(before))
            return site

        for indices, symbol in ordered:
            members = [rows[index] for index in indices]
            independent = members[0].unit in self._independent_units
            text, inputs, outputs = _typed_slice(module, members, entry.sym_name.data, independent=independent)
            slices[symbol] = text
            calls = {row.call for row in members}
            devices.add(site := call(symbol, inputs, outputs, members[-1].call))
            for old, new in zip(outputs, site.results, strict=True):
                old.replace_uses_with_if(new, lambda use: use.operation not in calls)
            for row in reversed(members):
                Rewriter.erase_op(row.call)
        for function in dict.fromkeys(row.function for row in rows):
            Rewriter.erase_op(function)

        operations = list(block.ops)[:-1]
        slots = {value: index for index, value in enumerate(block.args)}
        commands = []
        for key, op in enumerate(operations):
            reads = [slots[value] for nested in op.walk() for value in nested.operands if value in slots]
            writes = list(range(len(slots), len(slots) + len(op.results)))
            slots.update(zip(op.results, writes, strict=True))
            target = "device" if op in devices else "host"
            commands.append({"key": key, "reads": reads, "writes": writes, "target": target})
        values = list(slots)
        returns = [slots[value] for value in block.last_op.operands]
        for region in assemble_regions(commands, returns, inputs=range(len(block.args))):
            if region["target"] == "device":
                continue
            symbol = f"__merlin_host_{len(hosts)}"
            if symbol in taken or symbol in slices:
                raise ValueError("host region symbols must be fresh")
            spans = [operations[key] for key in region["operations"]]
            inputs, outputs = ([values[slot] for slot in region[port]] for port in ("inputs", "outputs"))
            hosts[symbol] = outline_host(inputs, outputs, spans)
            site = call(symbol, inputs, outputs, spans[0])
            for slot, old, new in zip(region["outputs"], outputs, site.results, strict=True):
                old.replace_all_uses_with(new)
                values[slot] = new
            for op in reversed(spans):
                Rewriter.erase_op(op)
        if any(op is not entry for op in module.ops):
            raise ValueError("an image graph supports only placed calls and host operations in its entry")
        entry.detach()
        graph = builtin.ModuleOp([*declarations, entry])
        graph.verify()
        return ir.print_generic(graph), slices, hosts

    def contracts(self) -> list[dict]:
        """Describe the checked dispatches for a compiler running in a separate sandbox."""
        return [self._contract(index, dispatch) for index, dispatch in enumerate(self.dispatches)]

    @staticmethod
    def _contract(index, dispatch):
        row = {"index": index, "function": dispatch.function.sym_name.data, "unit": dispatch.unit,
               "mapping": dispatch.mapping, "sites": dispatch.sites, "schedule": dispatch.schedule,
               "retained_operand": dispatch.retained_operand, "bound_tile": dispatch.is_tile,
               "command_proof": dispatch.requires_command_proof}
        if dispatch.schedule:
            conv = dispatch.window()
            row["window"] = asdict(conv.window) | {
                "output_spatial": conv.window.output_spatial, "filters": conv.filters,
                "image_permutation": conv.image_permutation, "weight_permutation": conv.weight_permutation,
                "transpose_output": conv.transpose_output,
            }
        elif dispatch.is_elementwise:
            row["elementwise"] = asdict(dispatch.elementwise())
        elif not dispatch.is_tile:
            row["projections"] = [asdict(product) for product in dispatch.projections()]
        return row


def _image_ports(rows, *, independent):
    """Return external operands and escaping results in image ABI order."""
    calls = {row.call for row in rows}
    produced = [value for row in rows for value in row.call.results]
    local = set(produced)
    inputs = [value for row in rows for value in row.call.operands if value not in local]
    outputs = [value for value in produced if not value.uses or any(use.operation not in calls for use in value.uses)]
    if independent:
        inputs = list(dict.fromkeys(inputs))
    return inputs, outputs


def _typed_slice(module, rows, entry, *, independent):
    """Return one dispatch or group as placed MLIR with its call's ports."""
    inputs, outputs = _image_ports(rows, independent=independent)
    block = Block(arg_types=[value.type for value in inputs])
    arguments = iter(block.args)
    mapped = dict(zip(inputs, block.args, strict=True)) if independent else {}
    for row in rows:
        operands = [mapped[value] if value in mapped else next(arguments) for value in row.call.operands]
        clone = func.CallOp(row.call.callee, operands, row.call.result_types)
        mapped.update(zip(row.call.results, clone.results, strict=True))
        block.add_op(clone)
    block.add_op(func.ReturnOp(*(mapped[value] for value in outputs)))
    function = func.FuncOp(entry, ([value.type for value in inputs], [value.type for value in outputs]), Region(block))
    functions = []
    for row in {row.function: row for row in rows}.values():
        # A result returned at the cut is no longer read only by later dispatches on its unit.
        attributes = dict(row.attributes)
        kept = [index for index in attributes["resident_results"].get_values()
                if row.call.results[index] not in outputs]
        attributes["resident_results"] = builtin.DenseArrayBase.from_list(builtin.i64, kept)
        functions.append(row.function.clone())
        functions[-1].attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(attributes)
    sliced = builtin.ModuleOp([function, *functions])
    sliced.attributes.update(module.attributes)
    unit = rows[0].unit
    sliced.attributes[outlined.UNITS] = builtin.DictionaryAttr({unit: module.attributes[outlined.UNITS].data[unit]})
    return ir.print_generic(sliced), inputs, outputs
