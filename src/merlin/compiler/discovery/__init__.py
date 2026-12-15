"""Discover legal dispatches and guarded rewrite opportunities in a verified program."""

from merlin.compiler.frontend import ir

from .contraction import dispatch_candidates
from .convolution_window import direct_regions
from .dispatch_proof import dispatch_evidence
from .finite_dot import finite_dot_candidates
from .readout_chain import readout_witness
from .padded_dot import padded_candidates
from .residency import grouped_product_regions, scaled_shared_regions
from .tile_rows import row_candidates


def discover(design, text, *, limit=256, regions_only=False):
    """Inspect the original SSA graph. Only directly dispatchable regions enter partitions."""
    if type(limit) != int or limit < 1:
        raise ValueError("positive enumeration limit required")
    module = ir.parse(text) if isinstance(text, str) else text
    module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    report = dispatch_candidates(design, ops, limit=limit, regions_only=regions_only)
    direct = list(direct_regions(design, ops, report["regions"]))
    if direct:
        report["direct_convolutions"] = direct
    groups = [*grouped_product_regions(ops, report["regions"]),
              *scaled_shared_regions(design, ops, report["regions"])]
    if groups:
        report["grouped_products"] = groups
    rewrites = [*padded_candidates(design, module), *row_candidates(design, module)]
    if rewrites:
        report["rewrite_candidates"] = rewrites
    finite = finite_dot_candidates(design, module)
    if finite:
        report["conditional_candidates"] = finite
    report["proof_obligations"] = {
        "dispatch": dispatch_evidence(design, module, report),
        "readouts": [{"region": i, "witness": witness} for i, region in enumerate(report["regions"])
                     if (witness := readout_witness(design, region)) is not None],
    }
    return report


def epilogue_regions(ops, *, producers, exit_op, attributes, mapping, parameters, admit):
    """Find adjacent single-use producers feeding declared operand ports of a live exit."""
    if not producers or any(type(port) is not int or port < 0 for _, port in producers):
        raise ValueError("an epilogue needs producers with nonnegative operand indices")
    for end in range(len(producers), len(ops) - 1):
        exit_ = ops[end]
        if (not isinstance(exit_, exit_op) or len(exit_.results) != 1 or not exit_.results[0].uses
                or any(exit_.attributes.get(k) != v for k, v in attributes.items())):
            continue
        start = end - len(producers)
        inputs = ops[start:end]
        if any(not isinstance(op, kind) or len(op.results) != 1 or not op.results[0].has_one_use()
               or port >= len(exit_.operands) or exit_.operands[port] is not op.results[0]
               for op, (kind, port) in zip(inputs, producers, strict=True)):
            continue
        if admit(*inputs, exit_):
            yield dict(ops=list(range(start, end + 1)), mapping=mapping, parameters=parameters)
