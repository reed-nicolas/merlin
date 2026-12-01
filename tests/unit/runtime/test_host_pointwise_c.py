import shutil
import subprocess

import pytest

from merlin.compiler.frontend.ir import entry_function, parse
from merlin.compiler.lower.host.pointwise_c import emit_bf16_relu


SOURCE = """
func.func @forward(%x: tensor<5xbf16>) -> tensor<5xbf16> {
  %empty = tensor.empty() : tensor<5xbf16>
  %result = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%x : tensor<5xbf16>) outs(%empty : tensor<5xbf16>) {
  ^bb0(%input: bf16, %unused: bf16):
    %zero = arith.constant 0.0 : bf16
    %negative = arith.cmpf olt, %input, %zero : bf16
    %out = arith.select %negative, %zero, %input : bf16
    linalg.yield %out : bf16
  } -> tensor<5xbf16>
  return %result : tensor<5xbf16>
}
"""


def test_host_relu_emits_qualified_storage_semantics(tmp_path):
    op = entry_function(parse(SOURCE)).body.block.first_op.next_op
    generated = emit_bf16_relu("relu", op)
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("a C compiler is required")
    harness = r"""
#include <assert.h>
int main(void) {
  const uint16_t x[5] = {0xbf80, 0x8000, 0x3f80, 0xff80, 0xffc0};
  uint16_t y[5];
  const void *inputs[] = {x};
  void *outputs[] = {y};
  assert(relu(0, inputs, outputs) == 0);
  assert(y[0] == 0 && y[1] == 0x8000 && y[2] == 0x3f80 && y[3] == 0 && y[4] == 0xffc0);
  return 0;
}
"""
    path = tmp_path / "relu.c"
    path.write_text("#include <stdint.h>\n#include <stddef.h>\n" + generated + harness)
    binary = tmp_path / "relu"
    subprocess.run([compiler, "-std=c11", "-Wall", "-Werror", path, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_host_relu_refuses_other_scalar_comparison():
    op = entry_function(parse(SOURCE.replace("olt", "ogt"))).body.block.first_op.next_op
    with pytest.raises(ValueError, match="ordered less-than zero"):
        emit_bf16_relu("relu", op)
