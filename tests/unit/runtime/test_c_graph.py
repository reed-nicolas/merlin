import shutil
import subprocess

import pytest

from merlin.runtime.c_graph import emit_c_graph
from merlin.runtime.graph import assemble_regions


def test_native_c_graph_executes_live_edges_and_propagates_failure(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required")
    rows = assemble_regions([
        dict(key="sum", reads=["x", "y"], writes=["sum"], target="host"),
        dict(key="square", reads=["sum"], writes=["square"], target="device"),
        dict(key="increment", reads=["square"], writes=["end"], target="host"),
    ], ["end", "square"], inputs=["x", "y"])
    compiled = emit_c_graph("run", rows, ["sum", "square", "increment"],
                            inputs=["x", "y"], returns=["end", "square"],
                            sizes=dict.fromkeys(["x", "y", "sum", "square", "end"], 4))
    assert compiled.workspace_bytes == 32
    harness = r"""
#include <assert.h>
int sum(void *ctx, const void *const *in, void *const *out) {
  (void)ctx; *(int *)out[0] = *(const int *)in[0] + *(const int *)in[1]; return 0;
}
int square(void *ctx, const void *const *in, void *const *out) {
  if (*(int *)ctx) return 7;
  const int value = *(const int *)in[0]; *(int *)out[0] = value * value; return 0;
}
int increment(void *ctx, const void *const *in, void *const *out) {
  (void)ctx; *(int *)out[0] = *(const int *)in[0] + 1; return 0;
}
int main(void) {
  _Alignas(16) unsigned char scratch[32];
  int x = 3, y = 5, end = 0, squared = 0, refuse = 0;
  const void *in[] = {&x, &y};
  void *out[] = {&end, &squared};
  assert(run(&refuse, in, out, scratch, sizeof scratch) == 0);
  assert(end == 65 && squared == 64);
  refuse = 1;
  x = 7;
  assert(run(&refuse, in, out, scratch, sizeof scratch) == 7);
  assert(end == 65 && squared == 64);
  refuse = 0;
  assert(run(&refuse, in, out, scratch, sizeof scratch) == 0);
  assert(end == 145 && squared == 144);
  return 0;
}
"""
    path = tmp_path / "graph.c"
    path.write_text(compiled.source + harness)
    program = tmp_path / "graph"
    subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", path, "-o", program], check=True)
    subprocess.run([program], check=True)


def test_native_c_graph_refuses_invalid_edges_before_emission():
    regions = [{"inputs": ["missing"], "outputs": ["out"]}]
    with pytest.raises(ValueError, match="reads undefined"):
        emit_c_graph("run", regions, ["op"], inputs=["x"], returns=["out"], sizes={"out": 4, "x": 4})
