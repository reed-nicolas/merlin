"""Common subexpressions that differ only in source provenance.

Every captured operation carries its own provenance (source op, region, original
sites), so two identical computations never compare equal and ordinary CSE keeps
both. Here provenance is left out of the comparison. An origin trace records
the absorbed ATen calls on the survivor. Operations marked ``prov.int8_conversion`` keep that
mark in the comparison, so no verifier anchor is merged away.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from xdsl.dialects.builtin import ArrayAttr, TensorType
from xdsl.ir import Operation
from xdsl.rewriter import Rewriter
from xdsl.traits import Pure, is_side_effect_free

from merlin.compiler.normalize.canonical import pure

ANCHOR = "prov.int8_conversion"


def _key(op) -> tuple:
    attributes = tuple(sorted((k, str(v)) for k, v in op.attributes.items() if not k.startswith("prov.") or k == ANCHOR))
    properties = tuple(sorted((k, str(v)) for k, v in op.properties.items()))
    return (op.name, tuple(map(id, op.operands)), tuple(str(r.type) for r in op.results), attributes, properties,
            len(op.regions))


def _same_regions(a, b) -> bool:
    return all(x.is_structurally_equivalent(y) for x, y in zip(a.regions, b.regions, strict=True))


def _declared_key(op: Operation) -> tuple | None:
    if (not op.has_trait(Pure, value_if_unregistered=False) or not is_side_effect_free(op)
            or op.regions or op.successors
            or ANCHOR in op.attributes or not all(isinstance(v.type, TensorType) for v in (*op.operands, *op.results))):
        return None
    locations = {"prov.original_sites", "prov.fqn", "prov.module", "m2m.fx_node"}
    attributes = frozenset((k, v) for k, v in op.attributes.items() if k not in locations)
    return type(op), op.name, tuple(op.operands), op.result_types, attributes, frozenset(op.properties.items())


def eliminate_common(function: Any, *, trace_origins=False,
                     declared: Callable[[Operation], bool] | None = None) -> int:
    """With a declaration, consider only selected Pure tensor ops and always trace their sites."""
    seen: dict[tuple, list] = defaultdict(list)
    count = 0
    for op in list(function.body.block.ops):
        if not op.results or not (pure(op) if declared is None else declared(op)):
            continue
        key = _key(op) if declared is None else _declared_key(op)
        if key is None:
            continue
        candidates = seen[key]
        kept = next((c for c in candidates if _same_regions(c, op)), None)
        if kept is None:
            candidates.append(op)
            continue
        if trace_origins or declared is not None:
            sites = dict.fromkeys(site for part in (kept, op) for site in part.attributes.get("prov.original_sites", ()))
            if sites:
                kept.attributes["prov.original_sites"] = ArrayAttr(sites)
        for old, new in zip(op.results, kept.results, strict=True):
            old.replace_all_uses_with(new)
        Rewriter.erase_op(op)
        count += 1
    return count
