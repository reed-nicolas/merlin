from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.contracts.numerics.tile_functions import evaluate, signature
from merlin.verification.reference import storage_dtype


def test_bf16_lookup_checks_every_word_and_table_identity():
    data = np.arange(65536, dtype="<u2")
    words = data ^ 0x8000
    table = words.astype("<u2").tobytes()
    engine = {"algorithm": "bf16_lookup", "sha256": sha256(table).hexdigest()}
    op = {"function": "negate", "tile": [256, 256], "instructions": ["neg"]}
    design = SimpleNamespace(software={"tile_operations": {"flip": op}},
                             numerics={"tile_functions": {"negate": engine}})
    assert signature(design, "flip") == (["tensor<256x256xbf16>"], ["tensor<256x256xbf16>"], False)
    x = data.reshape(256, 256).view(storage_dtype("bf16"))
    result, = evaluate(design, "flip", [x], None, tables={"negate": table})
    assert result.dtype == x.dtype and result.shape == x.shape and result.tobytes() == table
    for bad in (None, {"negate": table[:-1]}, {"negate": bytes(len(table))}):
        with pytest.raises(ValueError, match="numerical table"):
            evaluate(design, "flip", [x], None, tables=bad)
    engine["sha256"] = "bad"
    with pytest.raises(ValueError, match="lookup"):
        signature(design, "flip")
