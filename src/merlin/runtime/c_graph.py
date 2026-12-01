"""Emit a synchronous C entry point for linked host and device regions."""

from dataclasses import dataclass
import re

from .graph import _check_edges

ALIGNMENT = 16
_C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


@dataclass(frozen=True)
class CGraph:
    declaration: str
    source: str
    workspace_bytes: int
    workspace_alignment: int = ALIGNMENT


def emit_c_graph(name, regions, functions, *, inputs, returns, sizes):
    """Bind validated regions to C functions and caller-owned byte buffers.

    Regions take a context, ordered input pointers, and ordered output pointers.
    Each call completes its writes before returning. A nonzero status aborts the
    sequence and leaves the public outputs untouched.
    """
    inputs, returns, regions, functions = tuple(inputs), tuple(returns), tuple(regions), tuple(functions)
    if len(regions) != len(functions) or len(set(inputs)) != len(inputs):
        raise ValueError("C graph needs one function per region and unique inputs")
    if name in functions or not all(isinstance(symbol, str) and _C_IDENTIFIER.fullmatch(symbol)
                                    for symbol in (name, *functions)):
        raise ValueError("invalid C graph symbol")
    _check_edges(regions, returns, inputs, "inputs", "outputs")
    values = (*inputs, *(slot for row in regions for slot in row["outputs"]))
    if set(sizes) != set(values) or any(type(size) is not int or size <= 0 for size in sizes.values()):
        raise ValueError("C graph needs a positive byte size for every slot")

    # Results live through the final copy. A region cannot write over any
    # operand read by the same call. Reuse whole, aligned blocks after last use.
    last_use = {slot: i for i, row in enumerate(regions) for slot in row["inputs"]}
    last_use.update(dict.fromkeys(returns, len(regions)))
    slots = {slot: f"inputs[{index}]" for index, slot in enumerate(inputs)}
    blocks = []
    workspace_bytes = 0
    for i, row in enumerate(regions):
        for slot in row["outputs"]:
            size = (sizes[slot] + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            block = next((b for b in blocks if b[1] >= size and b[2] < i), None)
            if block is None:
                block = [workspace_bytes, size, i]
                blocks.append(block)
                workspace_bytes += size
            block[2] = last_use.get(slot, i)
            slots[slot] = f"scratch + {block[0]}u"

    declaration = (f"int {name}(void *context, const void *const *inputs, void *const *outputs,"
                   " void *workspace, size_t capacity)")
    lines = ["#include <stddef.h>", "#include <stdint.h>", "#include <string.h>"]
    for function in dict.fromkeys(functions):
        lines.append(f"int {function}(void *, const void *const *, void *const *);")
    lines += ["", declaration + " {"]
    if inputs:
        condition = " || ".join(["!inputs", *(f"!inputs[{i}]" for i in range(len(inputs)))])
        lines.append(f"  if ({condition}) return -1;")
    else:
        lines.append("  (void)inputs;")
    if returns:
        condition = " || ".join(["!outputs", *(f"!outputs[{i}]" for i in range(len(returns)))])
        lines.append(f"  if ({condition}) return -1;")
    else:
        lines.append("  (void)outputs;")
    if workspace_bytes:
        lines += [f"  if (!workspace || capacity < {workspace_bytes}u || (uintptr_t)workspace % {ALIGNMENT}u) return -1;",
                  "  unsigned char *scratch = workspace;"]
    else:
        lines += ["  (void)workspace;", "  (void)capacity;"]
    lines.append("  int status;" if regions else "  (void)context;")
    for function, row in zip(functions, regions, strict=True):
        arguments = ", ".join(slots[slot] for slot in row["inputs"])
        results = ", ".join(slots[slot] for slot in row["outputs"])
        args = f"(const void *[]){{{arguments}}}" if arguments else "NULL"
        outs = f"(void *[]){{{results}}}" if results else "NULL"
        lines += [f"  status = {function}(context, {args}, {outs});", "  if (status) return status;"]
    lines.extend(f"  memmove(outputs[{i}], {slots[slot]}, {sizes[slot]}u);" for i, slot in enumerate(returns))
    lines.extend(["  return 0;", "}", ""])
    return CGraph(declaration + ";", "\n".join(lines), workspace_bytes)
