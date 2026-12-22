"""Stored tensors share one open file."""

import json
import os
import struct
import sys

import numpy as np
import pytest

from merlin.verification.numerical import read_safetensors


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts the entries of /proc/self/fd")
def test_a_file_of_many_tensors_holds_one_descriptor(tmp_path):
    saved = {f"t{i}": np.arange(i, i + 6, dtype=(np.uint8, np.float32, np.int64)[i % 3]).reshape(2, 3)
             for i in range(100)}
    saved["scalar"] = np.array(3.5, np.float32)
    saved["empty"] = np.zeros((0, 4), np.float32)
    header, data = {}, b""
    for key, value in saved.items():
        header[key] = {"dtype": {"uint8": "U8", "float32": "F32", "int64": "I64"}[value.dtype.name],
                       "shape": value.shape, "data_offsets": [len(data), len(data) + value.nbytes]}
        data += value.tobytes()
    header = json.dumps(header).encode()
    (tmp_path / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
    before = len(os.listdir("/proc/self/fd"))
    tensors = read_safetensors(tmp_path / "weights.safetensors")
    assert len(os.listdir("/proc/self/fd")) - before == 1
    assert tensors.keys() == saved.keys()
    for key, value in saved.items():
        assert tensors[key].dtype == value.dtype and tensors[key].shape == value.shape
        assert tensors[key].tobytes() == value.tobytes()
