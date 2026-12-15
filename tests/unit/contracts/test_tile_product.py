from types import SimpleNamespace

import numpy as np

from merlin.contracts.numerics.tile_functions import evaluate, signature
from merlin.verification.reference import storage_dtype


def test_equal_tile_product_rounds_midpoints_to_even():
    op = {"function": "multiply", "tile": [1, 2], "instructions": ["mul"]}
    design = SimpleNamespace(software={"tile_operations": {"product": op}},
                             numerics={"tile_functions": {"multiply": "bf16_mul_rne"}})
    assert signature(design, "product") == (["tensor<1x2xbf16>"] * 2, ["tensor<1x2xbf16>"], False)
    dtype = storage_dtype("bf16")
    x = np.array([[129 / 128, 131 / 128]], dtype)
    y = np.full((1, 2), 1.5, dtype)
    result, = evaluate(design, "product", [x, y], None)
    assert result.tobytes() == np.array([[194 / 128, 196 / 128]], dtype).tobytes()
