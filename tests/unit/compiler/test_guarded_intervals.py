import ctypes
import subprocess

import pytest

from merlin.compiler.placement.guarded import Alternative, select_guarded
from merlin.runtime.abi import Param
from merlin.runtime.graph import assemble_regions, link_regions
from merlin.runtime.static import static_driver


def example():
    rows = [dict(key="a", target="host", op="a", reads=["x"], writes=["t"]),
            dict(key="b", target="device", op="b", reads=["t"], writes=["u", "v"])]
    rule = Alternative("two", (("a", "host", "x", "t"), ("b", "device", "t", "uv")),
                       0, ("x",), lambda rows, slots: {})
    regions = assemble_regions(rows, ["u", "v"], inputs=["x"])
    return dict(instructions=rows, regions=regions, returns=["u", "v"]), rule


def test_cover():
    program, rule = example()
    hit, = select_guarded(program, [rule, rule])
    assert hit["outputs"] == ["u", "v"] and hit["inputs"] == ["x"]
    program["instructions"][1]["reads"] = ["x"]
    assert not select_guarded(program, [rule])
    program["instructions"][1]["reads"] = ["t"]
    program["returns"].append("t")
    assert not select_guarded(program, [rule])


def test_guarded_driver(tmp_path):
    program, rule = example()
    graph = link_regions(program["regions"], ["u", "v"], lambda r: None, inputs=["x"])
    choice = dict(entry="hit", start="a", end="b", inputs=["x"], outputs=["u", "v"],
                  guard=dict(extent=100, slot_bytes=32))
    driver = static_driver(graph, inputs=["x"], returns=["u", "v"],
                           types={k: Param(k, "i64", (1,)) for k in "xtuv"},
                           entries=[("a", None), ("b", None)], alternatives=[choice])
    source = tmp_path / "driver.c"
    source.write_text(driver.source + """
#define PHASE(name) int name(void *ctx,const void *const *in,void *const *out)
PHASE(a) { memcpy(out[0], in[0], 8); return 0; }
PHASE(b) { memcpy(out[0], in[0], 8); *(int64_t *)out[1] = -1; return 0; }
PHASE(hit) {
  if ((uintptr_t)in[0] % 32) return 1;
  for (int i = 8; i < 32; ++i) if (((unsigned char *)in[0])[i]) return 2;
  memcpy(out[0], in[0], 8); *(int64_t *)out[1] = 1; return 0;
}
int run(int64_t x, int64_t *a, int64_t *b) {
  _Alignas(16) char scratch[128];
  return merlin_forward(NULL,(const void *[]){&x},(void *[]){a,b},scratch,sizeof scratch);
}
""")
    library = tmp_path / "driver.so"
    subprocess.run(["cc", "-shared", "-fPIC", source, "-o", library], check=True)
    run = ctypes.CDLL(str(library)).run
    for index in (0, 99, -1, 100, 2**32 + 1):
        a, b = ctypes.c_int64(), ctypes.c_int64()
        assert run(ctypes.c_int64(index), ctypes.byref(a), ctypes.byref(b)) == 0
        assert (a.value, b.value) == (index, 1 if 0 <= index < 100 else -1)


def test_alternative_does_not_reuse_input_storage_for_exit():
    rows = [dict(target="device", operations=[key], inputs=[a], outputs=[b])
            for key, a, b in (("p", "x", "r"), ("a", "r", "t"), ("b", "t", "u"))]
    graph = link_regions(rows, ["u"], lambda r: None, inputs=["x"])
    driver = static_driver(graph, inputs=["x"], returns=["u"], types={k: Param(k, "i64", (1,)) for k in "xrtu"},
                           entries=[("p", None), ("a", None), ("b", None)],
                           alternatives=[dict(start="a", end="b", entry="hit", inputs=["r"], outputs=["u"])])
    assert driver.workspace_bytes == 48
    assert "hit(context, (const void *[]){scratch + 0u}, (void *[]){scratch + 32u}" in driver.source


def test_alternative_cannot_read_view_of_skipped_result():
    rows = [dict(target="device", operations=[key], inputs=[a], outputs=[b])
            for key, a, b in (("a", "x", "t"), ("b", "view", "u"))]
    graph = link_regions(rows, ["u"], lambda r: None, inputs=["x"],
                         aliases={"view": dict(base="t", offset=0, strides=(1,))})
    types = {key: Param(key, "i64", (2,)) for key in ("x", "t", "view", "u")}
    choice = dict(start="a", end="b", entry="hit", inputs=["view"], outputs=["u"])
    with pytest.raises(ValueError, match="alternative differs from linked interval"):
        static_driver(graph, inputs=["x"], returns=["u"], types=types,
                      entries=[("a", None), ("b", None)], alternatives=[choice])
