"""Attribute names shared by the placed MLIR producer and its consumers."""

PLACEMENT = "merlin.placement"
UNITS = "merlin.units"
REUSE = "merlin.tile_reuse"
REGION = "merlin.region"  # The operations of one computation that a backend chose, until it is placed.
