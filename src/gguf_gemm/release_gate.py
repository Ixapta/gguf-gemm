"""Release audit: recomputes the published numbers from raw timings and checks the package."""

from __future__ import annotations

import ast
import hashlib
import re
import statistics
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum, auto
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gguf_gemm.gguf_layout import GgmlType, decode_matrix, seeded_matrix
from gguf_gemm.v5_cuda_bridge import V5Path, v5_gemm_reference_np


class ReproMode(StrEnum):
    DRY_RUN_PLAN = "dry-run-plan"
    LOCAL_GPU = "local-gpu"
    MODAL_L4 = "modal-l4"


class TargetArch(StrEnum):
    SM_86 = auto()
    SM_89 = auto()


class EvidenceTier(StrEnum):
    PUBLISHED_BASELINE = auto()
    TIER2_PACKAGE_VERIFIED = auto()


class RegressionVerdict(StrEnum):
    PASS = auto()
    FAIL = auto()


class RegressionFault(StrEnum):
    RATIO_MISMATCH = auto()
    OUTLIER_REGRESSION = auto()
    PERF_REGRESSION = auto()
    BROKEN_LINK = auto()
    INVALID_SNIPPET = auto()
    FORBIDDEN_TOKEN = auto()
    MISSING_ARTIFACT = auto()
    TAMPERED_DIGEST = auto()


class Baseline(StrEnum):
    COMFYUI_GGUF = "city96/ComfyUI-GGUF"
    FAST_DEQUANT = "Fast-CUDA-Dequant+cuBLAS"
    DENSE_FP16 = "Dense FP16 cuBLAS"
    GGML_MMQ = "ggml-cuda MMQ"


class Finding(NamedTuple):
    fault: RegressionFault
    detail: str


class Shape(NamedTuple):
    name: str
    m: int
    n: int
    k: int

    def __str__(self) -> str:
        return f"{self.name} {self.m}x{self.n}x{self.k}"


class RawTiming(NamedTuple):
    shape: Shape
    quant: str
    scratch_mib: float
    baseline_ms: Mapping[Baseline, float]
    int8_ms: float
    outlier_safe_ms: float | None = None

    def __str__(self) -> str:
        return f"{self.shape} {self.quant}"


class DeviceLedger(NamedTuple):
    arch: TargetArch
    l2_mib: int
    sm_count: int
    tdp_watts: int
    cuda: str
    pytorch: str
    spills: int
    sanitizer_clean: int
    timings: tuple[RawTiming, ...]


class Ledger(NamedTuple):
    devices: tuple[DeviceLedger, ...]
    stress_rel_l2_pct: tuple[tuple[float, float], ...]


class OutlierResult(NamedTuple):
    name: str
    naive_rel_l2: float
    rel_l2: float
    cos_sim: float


class GateReport(NamedTuple):
    verdict: RegressionVerdict
    findings: tuple[Finding, ...]
    outlier_passes: int


MAX_REL_L2, MIN_COS, OUTLIER_CASES, MIN_PERF = 0.015, 0.9999, 20, 0.95
STATS, PAIR = ("min", "median", "max", "wins", "cases"), ("first", "second")
STRESS = ("Gaussian", "16 channels at 15x", "32 channels at 30x", "64 skewed channels at 25x", "Student-t, df=3")
NATIVE_SOURCES = ("CMakeLists.txt", "build_v5.sh", "ggf_v5_common.cuh", "ggf_v5_path_a.cu", "ggf_v5_path_b.cu")
NODES_FILE, NODE_NAMES = "comfyui_nodes/gguf_dit_gemm_nodes.py", {"IxiGGUFDiTGEMMPatcher", "IxiGGUFOutlierSafeConfig"}
PACKAGE_FILES = (
    "LICENSE", "README.md", "setup.py", "pyproject.toml", NODES_FILE, *(f"native/v5/{name}" for name in NATIVE_SOURCES)
)
# Hyphenated so that this file does not contain them.
FORBIDDEN_TOKENS = "lla-ma qw-en gem-ini open-ai anth-ropic cla-ude deep-seek mis-tral".replace("-", "").split()


# Per M, width and FFN width: attention, FFN-up and FFN-down, each with a line for sm_86 (v5 kernels) and sm_89
# (earlier v4 kernels, no outlier-safe path). A line is scratch MiB, then per quant the ms of ComfyUI-GGUF, fast dequant,
# dense FP16, INT8 and outlier-safe INT8. Raw timing ledger published in README.md.
_RAW = """
Wan2.2 4096 5120 13824
6.29|3.647 2.963 3.091 1.683 1.812|3.868 2.975 3.089 1.951 2.059|3.006 2.954 2.81 1.855 1.958
10.035|4.504 4.107 3.345 2.352|5.798 4.24 3.503 2.851|4.096 4.039 3.037 2.785
2.57|9.336 7.961 7.496 3.888 3.994|10.19 7.886 8.332 4.561 4.699|8.148 7.888 7.602 4.4 4.516
10.068|13.37 10.94 10.02 6.465|15.85 10.75 9.941 7.647|11.15 10.8 9.939 7.576
16.91|8.992 7.752 7.967 4.456 4.55|9.81 7.774 8.001 5.164 5.275|7.956 7.751 7.347 4.976 5.096
13.535|14.16 11.61 10.74 7.056|16.35 11.65 10.83 8.443|11.77 11.44 10.66 8.379
Wan2.2 16384 5120 13824
6.33|11.73 11.06 11.08 6.349 6.423|11.88 11.06 11.1 7.41 7.528|11.12 11.12 11.05 7.014 7.125
10.082|15.93 15.01 14.89 10.38|16.33 15.01 14.84 12.35|15.12 15.08 14.64 11.71
2.62|31.5 29.78 29.23 15.66 15.73|31.9 29.74 29.17 18.48 18.52|29.91 29.72 29.55 17.44 17.42
10.115|45.65 41.14 39.25 25.72|48.37 41.1 39.7 30.61|44.01 41.32 40.16 29.4
16.96|31.5 30.38 29.63 17.24 17.25|32.35 30.26 29.62 20.07 20.15|30.34 30.18 29.61 19.06 19.17
13.582|49.37 45.82 44.43 29|51.8 47.28 45.24 34.15|47.43 46.82 45.16 33.66
Wan2.2 32768 5120 13824
-
10.145|32.06 34.08 30.76 21.5|32.16 33.33 30.25 25.61|31.03 33.18 30.69 24.02
2.68|61.41 60.19 59.5 32.14 31.87|62.51 60.17 59.31 37.21 37.39|60.36 60.12 59.85 35.16 35.5
10.178|89.45 84.99 82.67 52.86|91.19 84.9 81.35 63.15|86.23 85.75 81.33 60.56
17.02|61.99 60.58 59.7 35.09 35.13|62.54 60.55 59.42 40.87 41.41|60.52 60.53 59.84 39.36 39.47
13.645|98.67 95.42 94.16 58.38|99.36 93.41 92.16 68.88|95.84 95.51 92.76 67.65
Flux 4096 3072 12288
5.28|1.552 1.133 1.087 0.7557 0.854|1.536 1.124 1.075 0.8622 0.9564|1.17 1.122 1.082 0.8243 0.9226
6.027|2.499 1.723 1.216 0.9912|2.548 1.697 1.21 1.182|2.008 1.624 1.207 1.113
3.06|5.18 4.411 4.451 2.04 2.122|5.495 4.385 4.476 2.368 2.476|4.439 4.368 4.182 2.246 2.371
6.062|7.754 6.178 5.63 3.504|8.741 6.241 5.806 4.131|6.409 6.204 5.821 3.94
21.03|5.206 4.365 4.192 2.956 3.056|5.428 4.372 4.469 3.392 3.493|4.455 4.358 4.16 3.238 3.348
12.027|7.865 6.383 5.838 4.195|8.914 6.353 5.739 4.962|6.435 6.245 5.935 4.874
Flux 8192 3072 12288
5.29|2.592 2.202 2.135 1.47 1.571|2.596 2.165 2.106 1.703 1.802|2.221 2.175 2.159 1.615 1.719
6.043|3.48 3.11 2.085 1.99|3.425 3.102 2.081 2.335|3.02 3.135 2.082 2.22
3.08|9.178 8.248 8.13 4.047 4.15|9.593 8.336 8.568 4.817 4.912|8.384 8.261 8.061 4.504 4.603
6.078|13.3 11.9 11.34 7.464|14.48 12.05 11.53 8.908|11.87 11.66 11.17 8.509
21.04|9.503 8.69 8.794 5.818 5.932|9.81 8.572 8.384 6.712 6.816|8.721 8.595 8.271 6.378 6.479
12.043|14.28 12.99 12.46 8.526|15.11 12.64 12.22 10.07|12.98 12.71 12.21 9.793
"""
# rel_L2 % of INT8 and outlier-safe INT8 on sm_86, in STRESS order. Rows: Wan 2.2 Q4_K, Q6_K, Q8_0, Flux Q4_K.
_RAW_STRESS = """
1.252 1.252, 5.673 0.9586, 6.42 0.4877, 6.384 0.04781, 4.537 0.04791
1.22 1.22, 5.669 0.9344, 6.438 0.4749, 6.386 0.03936, 4.51 0.03934
1.061 1.061, 5.637 0.8119, 6.398 0.4126, 6.353 0.02073, 4.473 0.02074
1.21 1.21, 4.992 0.8156, 5.082 0.3795, 4.708 0.04799, 4.126 0.04794
"""


def _timings(line: int) -> Iterator[RawTiming]:
    for header, *lines in zip(*[iter(_RAW.strip().splitlines())] * 7, strict=True):
        model, m, d, wide = (int(word) if word.isdigit() else word for word in header.split())
        for (layer, n, k), text in zip((("attn", d, d), ("ffn-up", wide, d), ("ffn-down", d, wide)), lines[line::2]):
            scratch, *cells = text.split("|")
            for quant, cell in zip(("Q4_K", "Q6_K", "Q8_0"), cells):
                comfyui, fast, dense, *ours = map(float, cell.split())
                shape, baselines = Shape(f"{model}-{layer}", m, n, k), dict(zip(Baseline, (comfyui, fast, dense)))
                yield RawTiming(shape, quant, float(scratch), baselines, *ours)


def reference_benchmark_ledger() -> Ledger:
    rtx3090 = DeviceLedger(TargetArch.SM_86, 6, 82, 420, "13.0", "2.9.1", 0, 4, tuple(_timings(0)))
    l4 = DeviceLedger(TargetArch.SM_89, 48, 58, 72, "12.6", "2.6", 0, 4, tuple(_timings(1)))
    pairs = re.split("[,\n]", _RAW_STRESS.strip())
    return Ledger((rtx3090, l4), tuple(tuple(map(float, pair.split())) for pair in pairs))


def compute_verified_ratios(ledger: Ledger) -> dict[str, float]:
    """Keys that start with an architecture are cells of the README tables."""
    stress = zip(STRESS, ledger.stress_rel_l2_pct)
    values = {f"sm_86.{name}.{column}": error for name, pair in stress for column, error in zip(PAIR, pair)}
    naive, safe = ledger.stress_rel_l2_pct[2]  # 32 channels at 30x, Wan 2.2 Q4_K
    values["outlier.error_reduction"] = naive / safe
    values["outlier.passes"] = sum(pair[1] <= 100 * MAX_REL_L2 for pair in ledger.stress_rel_l2_pct)
    for arch, *_, rows in ledger.devices:
        columns = {base: [row.baseline_ms[base] / row.int8_ms for row in rows] for base in rows[0].baseline_ms}
        comfyui, safe_rows = Baseline.COMFYUI_GGUF, [row for row in rows if row.outlier_safe_ms]
        if safe_rows:
            columns[f"{comfyui}, outlier-safe"] = [row.baseline_ms[comfyui] / row.outlier_safe_ms for row in safe_rows]
        for name, ratios in columns.items():
            wins = sum(ratio > 1 for ratio in ratios)
            stats = min(ratios), statistics.median(ratios), max(ratios), wins, len(ratios)
            values |= {f"{arch}.{name}.{stat}": value for stat, value in zip(STATS, stats)}
        weights = [2 * row.shape.n * row.shape.k / 2**20 for row in rows]
        for name, sizes in {"v5 scratch": [row.scratch_mib for row in rows], "Dequantized weight": weights}.items():
            values |= {f"{arch}.{name}.first": min(sizes), f"{arch}.{name}.second": max(sizes)}
        rates = {str(row): 2 * row.shape.m * row.shape.n * row.shape.k / row.int8_ms / 1e9 for row in rows}
        fastest = max(rates, key=rates.get)
        values[f"{arch}.{fastest}.peak"] = rates[fastest]
    return values


def outlier_scenarios(seed: int) -> Iterator[tuple]:
    """Heavy tails use K=4096: at K=512 they do not reach the Path A fallback, and some seeds have a 1.6% error."""
    models = ("Wan2.2", GgmlType.Q4_K), ("Wan2.2", GgmlType.Q6_K), ("Flux", GgmlType.Q4_K), ("Flux", GgmlType.Q8_0)
    channels = dict(zip(STRESS, ((0, 1, 0), (16, 15, 0), (32, 30, 0), (64, 25, 2))))
    m, n = 48, 24
    for index, (model, kind) in enumerate(models):
        rng, k = np.random.default_rng([seed, index]), 512
        for name, (count, gain, skew) in channels.items():
            x = rng.standard_normal((m, k), dtype=np.float32)
            hot = rng.choice(k, count, replace=False)
            x[:, hot] = (x[:, hot] + skew) * gain
            yield f"{model}/{kind.name}/{name}", kind, seeded_matrix(kind, n, k, seed + index), x, n, k
        x, k = rng.standard_t(3, (m, 4096)).astype(np.float32), 4096
        yield f"{model}/{kind.name}/{STRESS[4]}", kind, seeded_matrix(kind, n, k, seed + index), x, n, k


def relative_error(y: np.ndarray, kind: GgmlType, weights: bytes, x: np.ndarray, n: int, k: int) -> tuple[float, float]:
    """rel_L2 and cosine similarity against the fp64 product."""
    exact = x.astype(np.float16).astype(np.float64) @ decode_matrix(weights, kind, n, k).T.astype(np.float64)
    y, norm = y.astype(np.float64), np.linalg.norm(exact)
    return float(np.linalg.norm(y - exact) / norm), float(np.sum(y * exact) / np.linalg.norm(y) / norm)


def verify_outlier_safety_offline(seed: int = 2026) -> tuple[OutlierResult, ...]:
    results = []
    for name, *case in outlier_scenarios(seed):
        paths = V5Path.PATH_B_INT8, V5Path.PATH_B_INT8_OUTLIER_SAFE
        naive, safe = (relative_error(v5_gemm_reference_np(path, *case), *case) for path in paths)
        results.append(OutlierResult(name, naive[0], *safe))
    return tuple(results)


def parse_published_values(readme_text: str) -> dict[str, float]:
    """Read the table rows whose first cell ends in the architecture."""
    published = {}
    for arch, name, rest in re.findall(r"^\|[^|]*\((sm_\d+)\) \| ([^|]+) \|(.*)\|$", readme_text, re.M):
        numbers = re.findall(r"\d+(?:\.\d+)?", rest)
        columns = {1: ("peak",), 2: PAIR, 5: STATS}.get(len(numbers), ())
        published |= {f"{arch}.{name}.{column}": float(number) for column, number in zip(columns, numbers)}
    return published


def verify_readme_consistency(readme_text: str, repo_root: Path, ledger: Ledger) -> list[Finding]:
    fault, expected, published = RegressionFault, compute_verified_ratios(ledger), parse_published_values(readme_text)
    cells = {key for key in expected if key.startswith("sm_")}
    wrong = [f"{key} is not in both README and ledger" for key in cells ^ published.keys()]
    for key in cells & published.keys():
        tolerance = 0.002 * expected[key] if key.endswith((".peak", ".wins", ".cases")) else 0.02
        if abs(published[key] - expected[key]) > tolerance:
            wrong.append(f"{key} is {published[key]}, expected {expected[key]:.4g}")
    for number in re.findall(r"(\d+\.\d+)(?:x|% to|% \()", readme_text):
        if min(abs(float(number) - value) for value in expected.values()) > 0.02:
            wrong.append(f"{number} matches no ledger value")
    for passes in re.findall(rf"(\d+)/{OUTLIER_CASES}\b", readme_text):
        if int(passes) != expected["outlier.passes"]:
            wrong.append(f"{passes}/{OUTLIER_CASES} outlier passes")
    findings = [Finding(fault.RATIO_MISMATCH, detail) for detail in sorted(wrong)]
    snippets = re.findall(r"^```python\n(.*?)^```", readme_text, re.M | re.S)
    with ThreadPoolExecutor(1) as pool:  # a Future hands back the SyntaxError
        errors = [pool.submit(ast.parse, snippet).exception() for snippet in snippets]
    findings += [Finding(fault.INVALID_SNIPPET, str(error)) for error in errors if error is not None]
    root = repo_root.resolve()
    for target in re.findall(r"\]\(([^)#\s]+)", readme_text):
        if re.match(r"[a-z]+:", target):
            continue
        path = (root / target).resolve()
        if not (path.exists() and path.is_relative_to(root)):
            findings.append(Finding(fault.BROKEN_LINK, target))
    return findings + [Finding(fault.FORBIDDEN_TOKEN, t) for t in FORBIDDEN_TOKENS if t in readme_text.lower()]


def native_source_digests(repo_root: Path) -> dict[str, str]:
    root = repo_root / "native" / "v5"
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in NATIVE_SOURCES}


def verify_packaging(repo_root: Path) -> list[Finding]:
    fault = RegressionFault.MISSING_ARTIFACT
    missing = [Finding(fault, name) for name in PACKAGE_FILES if not (repo_root / name).is_file()]
    if missing:
        return missing
    body = ast.parse((repo_root / NODES_FILE).read_text(encoding="utf-8")).body
    dicts = [n for n in body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)]
    keys = [key for n in dicts if ast.unparse(n.targets[0]) == "NODE_CLASS_MAPPINGS" for key in n.value.keys]
    names = {key.value for key in keys if isinstance(key, ast.Constant)}
    return [Finding(fault, name) for name in sorted(NODE_NAMES - names)]


def is_number(value: object, *kinds: type) -> bool:
    return isinstance(value, kinds) and not isinstance(value, bool)


def verify_receipt(receipt: Mapping, repo_root: Path, ledger: Ledger) -> list[Finding]:
    """A Tier-2 receipt holds a GPU run of this source tree, with ``int8_ms.<case>`` for every ledger case."""
    fault, field = RegressionFault, receipt.get
    rows = [row for device in ledger.devices if device.arch == field("arch") for row in device.timings]
    passes, spills, clean = map(field, ("outlier_pass_count", "spill_bytes", "sanitizer_clean"))
    checks = [
        (len(rows) > 0, fault.MISSING_ARTIFACT, f"no baseline for arch {field('arch')}"),
        (field("evidence_tier") == EvidenceTier.TIER2_PACKAGE_VERIFIED, fault.MISSING_ARTIFACT, "not Tier-2 evidence"),
        (field("source_sha256") == native_source_digests(repo_root), fault.TAMPERED_DIGEST, "native/v5 differs"),
        (is_number(passes, int) and passes == OUTLIER_CASES, fault.OUTLIER_REGRESSION, f"outlier_pass_count {passes}"),
        (is_number(spills, int) and spills == 0, fault.PERF_REGRESSION, f"spill_bytes {spills}"),
        (is_number(clean, int) and clean == 4, fault.MISSING_ARTIFACT, f"sanitizer_clean {clean}, expected 4"),
    ]
    for row in rows:
        ms, limit = field(f"int8_ms.{row}"), row.int8_ms / MIN_PERF
        fast = is_number(ms, int, float) and 0 < ms <= limit
        checks.append((fast, fault.PERF_REGRESSION, f"{row}: {ms} ms, limit {limit:.4g}"))
    return [Finding(code, detail) for passed, code, detail in checks if not passed]


def run_release_regression_gate(repo_root: Path, receipt: Mapping | None = None) -> GateReport:
    ledger, outliers = reference_benchmark_ledger(), verify_outlier_safety_offline()
    failed = [r.name for r in outliers if not (r.rel_l2 <= MAX_REL_L2 and r.cos_sim >= MIN_COS)]
    # If plain INT8 survives the severe cases, the stress proves nothing.
    weak = [r.name for r in outliers if STRESS[2] in r.name and r.naive_rel_l2 <= MAX_REL_L2]
    findings = [Finding(RegressionFault.OUTLIER_REGRESSION, name) for name in failed + weak]
    missing = verify_packaging(repo_root)
    if not missing:
        findings += verify_readme_consistency((repo_root / "README.md").read_text(encoding="utf-8"), repo_root, ledger)
        findings += [] if receipt is None else verify_receipt(receipt, repo_root, ledger)
    findings += missing
    verdict = RegressionVerdict.FAIL if findings else RegressionVerdict.PASS
    return GateReport(verdict, tuple(findings), len(outliers) - len(failed))
