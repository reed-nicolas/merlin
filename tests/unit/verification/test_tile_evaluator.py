"""A tile is evaluated only with the design that it names, whose digest is asked for once."""

from types import SimpleNamespace

import pytest

from merlin.verification import tile
from merlin.verification.reference import ReferenceError


def test_each_tile_is_compared_with_a_digest_that_is_made_once(monkeypatch):
    asked = []

    class Design:
        name = "unit"

        @property
        def sha256(self):
            asked.append(self)
            return "right"

    def call(digest, unit="unit"):
        attributes = {"unit": unit, "mapping": "dot", "design_sha256": digest}
        return SimpleNamespace(name="merlin_iface.tile", operands=(), results=(),
                               attributes={key: SimpleNamespace(data=value) for key, value in attributes.items()})

    monkeypatch.setattr(tile, "virtual_tile_signatures", lambda design: {})
    evaluate = tile.evaluator([Design()])
    for op, error in ((call("right"), "no executable reference"), (call("wrong"), "a different selected design"),
                      (call("right", "other"), "no selected design"), (call("right"), "no executable reference")):
        with pytest.raises(ReferenceError, match=error):
            evaluate(op, {})
    assert len(asked) == 1
