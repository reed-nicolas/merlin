import hashlib
from importlib.resources import files
import shutil
import subprocess

import pytest

from merlin.contracts.soc import soc_description
from merlin.runtime.uniform_sparse_memory import UniformSparseByteMemory


def test_physical_region_geometry_is_declared():
    document = {
        "schema": "merlin.soc_description.v1",
        "clocks": [],
        "resources": [{"id": "owner", "clock_domain": None, "capacity_bytes": 4096, "evidence": "fixture"}],
        "memory_regions": [{"id": "ddr", "base": 8192, "capacity_bytes": 4096,
                            "owner": "owner", "evidence": "fixture"}],
    }
    assert soc_description(document).memory_region("ddr").end == 12288
    document["memory_regions"][0]["capacity_bytes"] = 0
    with pytest.raises(ValueError):
        soc_description(document)


def test_sparse_memory_preserves_nondefault_bytes_and_owns_reads():
    torch = pytest.importorskip("torch")
    memory = UniformSparseByteMemory(6000, default_byte=19)
    data = torch.tensor([0, 1, 0, 2], dtype=torch.uint8)
    memory[4094:4098] = data
    data.zero_()
    read = memory[4093:4099]
    assert read.tolist() == [19, 0, 1, 0, 2, 19]
    read.zero_()
    assert memory[4094:4098].tolist() == [0, 1, 0, 2]


def test_baremetal_output_hash_matches_sha256(tmp_path):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("a C compiler is required")
    header = files("merlin.runtime") / "output_sha256.h"
    source = tmp_path / "test.c"
    source.write_text(header.read_text() + r"""
#include <stdio.h>
int main(void) {
  const uint8_t input[] = {0, 12, 127, 255};
  uint8_t digest[32];
  merlin_sha256 state;
  merlin_sha256_init(&state);
  merlin_sha256_update(&state, input, sizeof input);
  merlin_sha256_final(&state, digest);
  for (size_t i = 0; i < sizeof digest; ++i) printf("%02x", digest[i]);
  return 0;
}
""")
    binary = tmp_path / "hash"
    subprocess.run([compiler, source, "-o", binary], check=True)
    assert subprocess.check_output([binary], text=True) == hashlib.sha256(bytes((0, 12, 127, 255))).hexdigest()
