import json
import re
import shutil
from pathlib import Path

import pytest

import gguf_gemm as pkg
from benchmarks import repro_vs_comfyui_gguf as repro, verify_package_regression as regression
from gguf_gemm import release_gate as gate
from gguf_gemm.release_gate import Baseline, RegressionFault as Fault

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
PEAK = "int8_ms.Flux-ffn-up 8192x12288x3072 Q4_K"  # 4.047 ms in v5; limit 4.26


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "repo"
    for name in (*gate.PACKAGE_FILES, *re.findall(r"\]\((\S+\.py)\)", README)):  # and what it links to
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, root / name)  # not the mode: REPO may be read-only
    return root


def receipt_for(root, arch="sm_86", /, **changes):
    device = next(device for device in pkg.reference_benchmark_ledger().devices if device.arch == arch)
    return {
        "arch": arch, "evidence_tier": "tier2_package_verified", "outlier_pass_count": 20, "sanitizer_clean": 4,
        "source_sha256": gate.native_source_digests(root), "spill_bytes": 0,
    } | {f"int8_ms.{row}": 1.04 * row.int8_ms for row in device.timings} | changes


def faults(report):
    return {finding.fault for finding in report.findings}


def test_raw_timings_reproduce_the_v5_summary():
    values = pkg.compute_verified_ratios(pkg.reference_benchmark_ledger())
    for name, claim in {
        "sm_86.city96/ComfyUI-GGUF": (1.37, 1.76, 2.54, 42, 42), "sm_86.Dense FP16 cuBLAS": (1.24, 1.58, 2.18, 42, 42),
        "sm_89.city96/ComfyUI-GGUF": (1.26, 1.58, 2.52, 45, 45), "sm_89.Dense FP16 cuBLAS": (0.89, 1.31, 1.61, 43, 45),
    }.items():
        assert [values[f"{name}.{stat}"] for stat in gate.STATS] == pytest.approx(claim, rel=0.005)
    claims = {
        "sm_86.Fast-CUDA-Dequant+cuBLAS.min": 1.27, "sm_86.Fast-CUDA-Dequant+cuBLAS.max": 2.16,
        "sm_86.Flux-ffn-up 8192x12288x3072 Q4_K.peak": 152.8, "sm_89.Wan2.2-attn 4096x5120x5120 Q4_K.peak": 91.3,
        "sm_86.v5 scratch.second": 21.0, "outlier.error_reduction": 13.16, "outlier.passes": 20,
    }
    assert {key: values[key] for key in claims} == pytest.approx(claims, rel=0.005)


def test_live_tree_passes_release_gate(tmp_path, capsys):
    status = regression.run_regression_cli([])
    assert (status, json.loads(capsys.readouterr().out)["findings"]) == (0, [])
    report = pkg.run_release_regression_gate(REPO)
    assert (report.verdict, report.findings, report.outlier_passes) == ("pass", (), 20)
    witness = tmp_path / "witness.json"
    witness.write_text(json.dumps([pkg.compute_verified_ratios(pkg.reference_benchmark_ledger()), report], sort_keys=True))
    assert json.loads(witness.read_text())[1][0] == "pass"


@pytest.mark.parametrize("seed", [2026, 1, 2])
def test_outlier_stress(seed):
    results = pkg.verify_outlier_safety_offline(seed)
    assert len({r.name for r in results}) == 20
    assert all(r.rel_l2 <= 0.015 and r.cos_sim >= 0.9999 for r in results)
    assert all(r.naive_rel_l2 > 0.015 for r in results if gate.STRESS[2] in r.name)


@pytest.mark.parametrize(("old", "new", "fault"), [
    ("| 2.54x |", "| 2.64x |", Fault.RATIO_MISMATCH),
    ("| 152.8 TF |", "| 154.8 TF |", Fault.RATIO_MISMATCH),
    ("| 43/45 |", "| 43/43 |", Fault.RATIO_MISMATCH),
    ("| 5.67% | 0.96% |", "| 5.67% | 0.69% |", Fault.RATIO_MISMATCH),
    ("runs also passed 20/20", "runs also passed 19/20", Fault.RATIO_MISMATCH),
    ("| 21.04 MiB |", "| 11.04 MiB |", Fault.RATIO_MISMATCH),
    ("(13.16x)", "(19.16x)", Fault.RATIO_MISMATCH),
    ("| RTX 3090 (sm_86) | Dense FP16 cuBLAS | 1.24x | 1.58x | 2.18x | 42/42 |\n", "", Fault.RATIO_MISMATCH),
    ("[MIT](LICENSE)", "[MIT](LICENSE.txt)", Fault.BROKEN_LINK),
    ("[MIT](LICENSE)", "[MIT](..)", Fault.BROKEN_LINK),
    ("def accelerate(model):", "def accelerate(model:", Fault.INVALID_SNIPPET),
    ("## License", "## " + "Qw" + "en", Fault.FORBIDDEN_TOKEN),
])
def test_edited_readme_fails(tree, old, new, fault):
    assert README.count(old) == 1
    (tree / "README.md").write_text(README.replace(old, new), encoding="utf-8")
    report = pkg.run_release_regression_gate(tree)
    assert (report.verdict, faults(report)) == ("fail", {fault})


@pytest.mark.parametrize("arch", list(pkg.TargetArch))
def test_valid_receipt_passes(tree, arch):
    report = pkg.run_release_regression_gate(tree, receipt_for(tree, arch))
    assert (report.verdict, report.findings) == ("pass", ())


@pytest.mark.parametrize(("changes", "fault"), [
    ({PEAK: 4.27}, Fault.PERF_REGRESSION), ({PEAK: float("nan")}, Fault.PERF_REGRESSION),
    ({"spill_bytes": 8}, Fault.PERF_REGRESSION), ({"outlier_pass_count": 19}, Fault.OUTLIER_REGRESSION),
    ({"spill_bytes": False}, Fault.PERF_REGRESSION), ({PEAK: True}, Fault.PERF_REGRESSION),
    ({"source_sha256": {}}, Fault.TAMPERED_DIGEST), ({"sanitizer_clean": 3}, Fault.MISSING_ARTIFACT),
    ({"arch": "sm_120"}, Fault.MISSING_ARTIFACT), ({"evidence_tier": "published_baseline"}, Fault.MISSING_ARTIFACT),
])
def test_bad_receipt_fails(tree, changes, fault):
    report = pkg.run_release_regression_gate(tree, receipt_for(tree, **changes))
    assert (report.verdict, faults(report)) == ("fail", {fault})


def test_changed_tree_fails(tree):
    receipt = receipt_for(tree)
    with (tree / "native/v5/ggf_v5_path_b.cu").open("a") as source:
        source.write("\n")
    assert faults(pkg.run_release_regression_gate(tree, receipt)) == {Fault.TAMPERED_DIGEST}
    nodes = tree / gate.NODES_FILE
    nodes.write_text(nodes.read_text().replace('"IxiGGUFDiTGEMMPatcher": Ixi', '"Other": Ixi'))
    assert faults(pkg.run_release_regression_gate(tree)) == {Fault.MISSING_ARTIFACT}
    (tree / "LICENSE").unlink()
    assert faults(pkg.run_release_regression_gate(tree)) == {Fault.MISSING_ARTIFACT}


def test_dry_run_plan(capsys):
    outputs = []
    for _ in range(2):
        assert repro.run_repro_cli(["--mode", "dry-run-plan", "--arch", "sm_86"]) == 0
        outputs.append(capsys.readouterr().out)
    plan = json.loads(outputs[0])
    assert outputs[0] == outputs[1] == json.dumps(plan, indent=2, sort_keys=True) + "\n"
    cases = {arch: {(row["case"], row["quant"]) for row in rows} for arch, rows in plan["matrices"].items()}
    assert (len(cases["sm_86"]), len(cases["sm_89"]), plan["quants"]) == (42, 45, ["Q4_K", "Q6_K", "Q8_0"])
    assert (len(plan["outlier_cases"]), plan["baselines"], plan["measured"]) == (20, list(Baseline), None)


def test_cli_exit_statuses(tmp_path, capsys):
    assert repro.run_repro_cli(["--mode", "local-gpu", "--arch", "sm_86"]) == 1
    assert "error: " in capsys.readouterr().err
    tier2 = ["--evidence-tier", "tier2_package_verified"]
    for run, argv in (
        (repro.run_repro_cli, ["--mode", "modal-l4", "--arch", "sm_86"]),
        (regression.run_regression_cli, tier2),
        (regression.run_regression_cli, [*tier2, "--receipt", str(tmp_path / "absent.json")]),
    ):
        with pytest.raises(SystemExit) as stopped:
            run(argv)
        assert stopped.value.code == 2
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(receipt_for(REPO, outlier_pass_count=19)))
    capsys.readouterr()
    assert regression.run_regression_cli([*tier2, "--receipt", str(receipt)]) == 1
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert [finding["fault"] for finding in findings] == ["outlier_regression"]
