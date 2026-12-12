"""Element maps for private, read-only views in a bare-pointer graph."""

from math import prod


def dense_strides(shape):
    return tuple(prod(shape[axis + 1:]) if extent > 1 else 0 for axis, extent in enumerate(shape))


def backing_slot(slot, aliases):
    if slot not in aliases:
        return slot
    alias = aliases[slot]
    return alias if isinstance(alias, str) else alias["base"]


def bounded_map(shape, backing_size, offset, strides):
    return (len(strides) == len(shape)
            and type(offset) is int and offset >= 0
            and all(type(step) is int and step >= 0 for step in strides)
            and offset + sum((size - 1) * step for size, step in zip(shape, strides, strict=True)) < backing_size)
