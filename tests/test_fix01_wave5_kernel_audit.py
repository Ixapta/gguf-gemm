"""Structure of the v5 kernels, their register budget and the lookup of native/."""

import re

import pytest

from gguf_gemm import v5_cuda_bridge as v5

COMMON, UNIT_A, UNIT_B = (
    (v5.NATIVE_V5_DIR / f"ggf_v5_{name}").read_text() for name in ("common.cuh", "path_a.cu", "path_b.cu")
)
LOG = "Function properties for {}\n0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
ZERO = "make_uint4(0, 0, 0, 0);"


def body(source, name):
    """Definition of ``name`` up to its closing brace, on one line."""
    found = re.search(rf"^[^\n;]*\b{name}\(.*?^}}", source, re.DOTALL | re.MULTILINE)
    return " ".join(found[0].split())


@pytest.mark.parametrize(("name", "parts"), [
    ("query_device", ["static int cached_dev = -1", "if (dev != cached_dev)"]),
    ("prepare_tiles", ["static int cfg_dev = -1", "dev.id != cfg_dev && cudaFuncSetAttribute(", "SMEM_BYTES<Type>"]),
    ("cp_async16_cg_zero", ["valid ? 16 : 0", '"cp.async.cg.shared.global [%0], [%1], 16, %2;"']),
    ("load_sb_W_async", ["#pragma unroll", "cp_async16_cg_zero(dst, src, valid)", f"(!valid) {{ *dst = {ZERO}"]),
    ("store_epilogue_256x128", ["__float22half2_rn", "hp < 2", "*(uint4*)(Y +", "sx0 = row_scale(m0)", "sw[8][2]"]),
    ("gemm_tile", [
        "cp_async16_cg_zero(A_smem", f"if (gn >= N) {{ *c0 = *c1 = {ZERO}", "AccT acc[4][8][4]",
        "#pragma unroll for (int mi = 0; mi < 4; ++mi) #pragma unroll for (int ni = 0; ni < 8; ++ni) mma(",
    ]),
])
def test_common_header(name, parts):
    text = body(COMMON, name)
    assert [part for part in parts if part not in text] == []


def test_units():
    scales = body(UNIT_B, "compute_weight_row_scales")
    assert "q4k_sub_sc_mn(" in scales
    assert not re.search(r"read_segment|decode_|load_codes", scales)
    assert "bulk > 0.0f &&" in body(UNIT_B, "select_outlier_channels_kernel")
    for source, kernel in ((UNIT_A, "gemm_pathA_256x128_v5"), (UNIT_B, "gemm_pathB_256x128_v5")):
        assert "Job" not in body(source, kernel)


@pytest.mark.parametrize("built", ["build_v5.sh", "build/libggf_v5.so"])
def test_native_root(tmp_path, built):
    package = tmp_path / "site-packages" / "gguf_gemm"
    marker = package / "native" / "v5" / built
    marker.parent.mkdir(parents=True)
    marker.touch()
    (tmp_path / "native").mkdir()
    assert v5._resolve_native_root(package / "bridge.py") == package / "native"
    assert v5._resolve_native_root(tmp_path / "src" / "pkg" / "bridge.py") == tmp_path / "native"
    assert v5._resolve_native_root() == v5.Path(__file__).resolve().parents[1] / "native"


@pytest.mark.parametrize(("registers", "clean"), [(212, True), (213, False), (244, False), (255, False)])
def test_register_budget(registers, clean):
    silent = LOG.format("_Z4kernA") + LOG.format("_Z4kernB")
    assert (v5.parse_ptxas_registers(silent), v5.audit_ptxas_log(silent, {"kern": 2})[1]) == ({}, [])
    log = f"{silent}info : Used {registers} registers\n"
    assert v5.parse_ptxas_registers(log) == {"_Z4kernB": registers}
    problems = v5.audit_ptxas_log(log, {"kern": 2})[1]
    assert problems == ([] if clean else [f"_Z4kernB: {registers} registers exceeds 212"])


def test_plans():
    assert v5.compute_dynamic_l2_plan(5120, 5120, 6 << 20, 82) == v5.L2Plan(1280, 2, 1)
    assert v5.compute_v5_workspace_bytes(v5.V5Path.PATH_B_INT8, 256, 256, 256, 6 << 20, 82) == 2048 + 65536
