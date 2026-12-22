from dataclasses import dataclass

from .abi import POINTER_LIST_ABI, Param, prototype
from .device_calls import HOST_TEMPORARY_ALIGNMENT as HOST_TEMPORARY_ALIGNMENT

ALIGNMENT = 16
# A table entry is a multiple of ALIGNMENT into the workspace, or an odd number that names an input.
_FILL_LIST = """static void merlin_list(void **list, const uint32_t *table, size_t count, const void *const *inputs,
                        unsigned char *scratch) {
  for (size_t i = 0; i < count; ++i)
    list[i] = table[i] & 1 ? (void *)inputs[table[i] >> 1] : scratch + table[i];
}"""


@dataclass(frozen=True)
class StaticDriver:
    source: str
    workspace_bytes: int


def static_driver(graph, *, inputs, returns, types, entries, host_temporaries=None, host_abis=None):
    """Emit calls and allocate scratch using the linked graph's release schedule.

    A callback must finish with its two pointer lists before it returns. The lists of all calls share one place in
    the workspace, so the stack does not hold them.

    ``host_abis`` asks for the same list in the calls of host regions. It gives the ABI that ``compile_host`` recorded
    for each region, and each must be POINTER_LIST_ABI. Without it, a host region takes one C argument for each pointer.
    """
    slots = {slot: 2 * i + 1 for i, slot in enumerate(inputs)}
    host_temporaries = host_temporaries or {}
    temporary_bytes = max(host_temporaries.values(), default=0)
    frames, free = {}, []
    workspace_bytes = 0
    declarations, calls = [], []
    empty, list_length = None, 0

    def pointer(slot):
        return f"inputs[{slots[slot] >> 1}]" if slots[slot] & 1 else f"scratch + {slots[slot]}u"

    for step, (entry, native) in zip(graph.steps, entries, strict=True):
        for slot in step.outputs:
            size = -(-types[slot].nbytes // ALIGNMENT) * ALIGNMENT
            if size == 0:
                if empty is None:
                    empty = workspace_bytes
                    workspace_bytes += ALIGNMENT
                slots[slot] = empty
                continue
            block = next((block for block in free if block[1] >= size), None)
            if block is None:
                block = (workspace_bytes, size)
                workspace_bytes += size
            else:
                free.remove(block)
            frames[slot] = block
            slots[slot] = block[0]
        table = [slots[slot] for slot in (*step.inputs, *step.outputs)]
        if (native is None or host_abis is not None) and table:
            list_length = max(list_length, len(table))
            calls.append(f"  {{ static const uint32_t table[] = {{{', '.join(f'{value}u' for value in table)}}};\n"
                         f"    merlin_list(list, table, {len(table)}u, inputs, scratch); }}")
        if native is not None:
            native = tuple(native)
            expected = [(types[slot].element, types[slot].shape, False) for slot in step.inputs]
            expected += [(types[slot].element, types[slot].shape, True) for slot in step.outputs]
            if [(param.element, param.shape, param.output) for param in native] != expected:
                raise ValueError(f"{entry}: native signature differs from the ordered graph slots")
            size = host_temporaries.get(entry)
            if host_abis is not None:
                if host_abis.get(entry) != POINTER_LIST_ABI:
                    raise ValueError(f"{entry}: the driver passes {POINTER_LIST_ABI}, the region has {host_abis.get(entry)}")
                declarations.append(f"void {entry}(void *, void *const *{', void *' if size else ''});")
                calls.append(f"  {entry}(NULL, list{', host_temporary' if size else ''});")
            else:
                pointers = [f"(const void *)({pointer(slot)})" for slot in step.inputs]
                pointers += [f"(void *)({pointer(slot)})" for slot in step.outputs]
                if size:
                    native = (*native, Param("temporary", "i8", (size,), output=True))
                    pointers.append("host_temporary")
                declarations.append(prototype(native, named=False).replace("forward(", f"{entry}(", 1) + ";")
                calls.append(f"  {entry}({', '.join(pointers)});")
        else:
            declarations.append(f"int {entry}(void *, const void *const *, void *const *);")
            calls.append(f"  if ((status = {entry}(context, (const void *const *)list, list + {len(step.inputs)}))) "
                         "return status;")
        for slot in step.release:
            if slot in frames:
                free.append(frames.pop(slot))
    checks = [f"!inputs[{i}]" for i in range(len(inputs))] + [f"!outputs[{i}]" for i in range(len(returns))]
    if inputs:
        checks.insert(0, "!inputs")
    if returns:
        checks.insert(0, "!outputs")
    lines = ["#include <stddef.h>", "#include <stdint.h>", "#include <string.h>", *dict.fromkeys(declarations),
             *([_FILL_LIST] if list_length else []),
             "static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,",
             "                          void *workspace, size_t capacity) {",
             "  (void)context; (void)inputs; (void)outputs; (void)workspace; (void)capacity;"]
    if checks:
        lines.append(f"  if ({' || '.join(checks)}) return -1;")
    alignment = ALIGNMENT
    if temporary_bytes:
        alignment = HOST_TEMPORARY_ALIGNMENT
        offset = -(-workspace_bytes // alignment) * alignment
        workspace_bytes = offset + temporary_bytes
    if list_length:
        list_offset = -(-workspace_bytes // ALIGNMENT) * ALIGNMENT
        workspace_bytes = list_offset + 8 * list_length
        if workspace_bytes >> 32:
            raise ValueError("static driver workspace exceeds the 32-bit offsets of its pointer tables")
    if workspace_bytes:
        lines.append(f"  if (!workspace || capacity < {workspace_bytes}u || (uintptr_t)workspace % {alignment}u) return -1;")
    place = f"(void **)(void *)(scratch + {list_offset}u)" if list_length else "NULL"
    lines.extend(["  unsigned char *scratch = workspace;", "  int status;", "  (void)scratch; (void)status;",
                  f"  void **list = {place};", "  (void)list;"])
    if temporary_bytes:
        lines.append(f"  void *host_temporary = scratch + {offset}u;")
    lines.extend(calls)
    lines.extend(f"  memmove(outputs[{i}], {pointer(slot)}, {types[slot].nbytes}u);" for i, slot in enumerate(returns))
    lines.extend(["  return 0;", "}", ""])
    return StaticDriver("\n".join(lines), workspace_bytes)
