import json
import subprocess

import numpy as np
import pytest

import gguf_gemm as pkg
from gguf_gemm import gguf_layout as gl, v5_cuda_bridge as v5

A, B, SAFE = v5.V5Path
CLEAN, SPLIT, DENSE = v5.OutlierRouteMode
RTX3090, L4 = (6 << 20, 82), (48 << 20, 58)
LOG = "Function properties for _Z4kern{}\n{} bytes stack frame, {} bytes spill stores, {} bytes spill loads\n"


def test_gate_library_and_witness(tmp_path):
    with subprocess.Popen(["env", f"OUT_DIR={tmp_path}", v5.NATIVE_V5_DIR / "build_v5.sh"]):
        gate = pkg.run_v5_build_gate(tmp_path / "gate")
    assert (gate.status, gate.problems) == (v5.V5GateStatus.PASSED, ())
    assert list(gate.kernels.values()) == [(0, 0, 0)] * v5.EXPECTED_V5_KERNEL_COUNT
    witness = tmp_path / "witness.json"
    witness.write_text(json.dumps([gate.ptx_sha256, sorted(gate.kernels)], sort_keys=True))
    assert [*map(len, json.loads(witness.read_text())[0].values())] == [64, 64]
    query = pkg.load_v5_library(tmp_path / "libggf_v5.so").ggf_v5_query_l2_plan
    out = [pointer._type_() for pointer in query.argtypes[2:]]
    assert query(5120, 5120, *out) == 0
    l2, sms, *plan = [number.value for number in out]
    assert pkg.compute_dynamic_l2_plan(5120, 5120, l2, sms) == v5.L2Plan(*plan)


@pytest.mark.parametrize("sizes", [(8, 0, 0), (0, 4, 0), (0, 0, 4), None])
def test_audits_fail_closed(sizes):
    clean = LOG.format(8, 0, 0, 0)
    assert v5.audit_ptxas_log(clean + LOG.format(12, 0, 0, 0), {"kern": 2})[1] == []
    assert v5.audit_ptxas_log(clean + (LOG.format(12, *sizes) if sizes else ""), {"kern": 2})[1]
    assert v5.audit_ptx(".entry gemm_pathA(\nlop3.b32", ["lop3.b32", "prmt.b32"]) == ["a GEMM kernel lacks prmt.b32"]


@pytest.mark.parametrize(("n", "k", "device", "plan"), [
    (5120, 5120, RTX3090, (1280, 2, 1)), (13824, 5120, RTX3090, (512, 2, 1)), (12288, 3072, RTX3090, (1024, 4, 2)),
    (5120, 5120, L4, (2048, 8, 8)), (5120, 13824, L4, (1792, 7, 3)),
])
def test_l2_plan_and_workspace(n, k, device, plan):
    assert pkg.compute_dynamic_l2_plan(n, k, *device) == v5.L2Plan(*plan)
    band = 4 * (4096 + n) + plan[0] * k
    sizes = [pkg.compute_v5_workspace_bytes(path, 4096, n, k, *device) for path in (A, B, SAFE)]
    assert sizes == [0, band, band + 10 * k + 512]


@pytest.mark.parametrize("kind", [12, 14, 8])
@pytest.mark.parametrize(("hot", "route", "limit"), [(0, CLEAN, 0.015), (32, SPLIT, 0.015), (100, DENSE, 0.001)])
def test_outlier_routes(kind, hot, route, limit):
    n, k, rng = 32, 4096, np.random.default_rng(7)
    x = rng.standard_normal((48, k), dtype=np.float32)
    x[:, :hot] *= 30
    weights = gl.seeded_matrix(kind, n, k, 5)
    scan = pkg.detect_outlier_channels_np(x)
    assert (scan.route, scan.columns.tolist()) == (route, list(range(hot)))
    exact = x.astype(np.float64) @ gl.decode_matrix(weights, kind, n, k).T
    errors = [pkg.v5_gemm_reference_np(path, kind, weights, x, n, k) - exact for path in (B, SAFE)]
    naive, safe = np.linalg.norm(errors, axis=(1, 2)) / np.linalg.norm(exact)
    assert safe <= limit
    assert route is not SPLIT or naive > 0.04


def test_faults(tmp_path):
    def argv(target="sm_89", level=3, flags=()):
        return pkg.assemble_v5_nvcc_argv(tmp_path / "a.cu", tmp_path / "a.cubin", target, level, tmp_path, flags)

    assert "-arch=sm_89" in argv()
    for call, fault in (
        (lambda: argv("sm_75"), "bad_arch"), (lambda: argv(level=4), "bad_opt_level"),
        (lambda: argv(flags=["-use_fast_math"]), "fast_math_forbidden"),
        (lambda: pkg.compute_dynamic_l2_plan(0, 256, *L4), "bad_shape"),
        (lambda: pkg.compute_dynamic_l2_plan(8, 100, *L4), "bad_alignment"),
        (lambda: pkg.load_v5_library(tmp_path / "libggf_v5.so"), "library_unavailable: .*/build_v5.sh"),
    ):
        with pytest.raises(v5.V5BridgeError, match=fault):
            call()
    assert pkg.run_v5_build_gate(tmp_path, toolchain=tmp_path).status is v5.V5GateStatus.TOOLCHAIN_ABSENT
    script = subprocess.run([v5.NATIVE_V5_DIR / "build_v5.sh", "-use_fast_math"], capture_output=True, text=True)
    assert (script.returncode, "fast-math is forbidden" in script.stderr) == (64, True)
    assert not [p for p in v5.Path(v5.__file__).parent.glob("*.py") if "ggf_gemm" + "_launch" in p.read_text()]
