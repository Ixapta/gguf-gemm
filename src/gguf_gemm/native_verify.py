"""Builds the native engine outside the source tree and inspects the binaries. No kernel is ever launched."""

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

_NATIVE_SENTINEL = "build.sh"


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "native"
    if (packaged / _NATIVE_SENTINEL).is_file():
        return packaged
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    if checkout.is_dir():
        return checkout
    return packaged if packaged.is_dir() else checkout


NATIVE_DIR = _resolve_native_root()
CUDA_TARGETS = ("sm_86", "sm_89", "sm_120")
CUDA_CHECKS = tuple(f"{check}:{target}" for target in CUDA_TARGETS for check in ("compile", "spills", "mma", "elf"))
# (kernel name fragment, PTX form, kernels per target). sm_86 has no FP8 mma.
MMA_FORMS = (
    ("gemm_fp16acc", "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16", (4, 4, 4)),
    ("Int8Lane", "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", (4, 4, 4)),
    ("Fp8Lane", "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", (0, 1, 1)),
)
FORBIDDEN = re.compile(r"\b(?:v?f?printf|malloc|free|alloca|new|delete|cudaMalloc\w*|cudaFree\w*|cublas\w*)\b")


class ToolchainState(StrEnum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"


class SanitizerMode(StrEnum):
    SUITE = "suite"
    OUT_OF_BOUNDS = "oob"


class NativeBuildError(RuntimeError):
    """build.sh failed for at least one target."""


@dataclass(frozen=True)
class CudaArtifact:
    target: str
    sha256: str
    problems: tuple[str, ...]


@dataclass(frozen=True)
class BuildReport:
    host_library: Path
    sanitizer: Path
    source_digests: tuple[str, str]  # before and after the build
    problems: tuple[str, ...]  # host library and source text
    toolchain: ToolchainState
    cuda: tuple[CudaArtifact, ...]
    not_performed: tuple[str, ...]  # missing evidence, never a pass


def default_nvcc_search() -> str:
    return f"{os.environ['PATH']}:{os.environ.get('CUDA_HOME', '/usr/local/cuda')}/bin"


def _env(scratch: Path, **extra: str) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "LC_ALL": "C", "TMPDIR": str(scratch), **extra}


def _run(*command: str | Path) -> str:
    env = _env(Path(command[-1]).parent)
    return subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout


def build_targets(native_dir: Path, out_dir: Path, targets: tuple[str, ...], nvcc: str) -> dict[str, str]:
    """Run build.sh once per target, side by side. Returns each target's compiler output."""
    command, env = ["sh", str(native_dir / "build.sh"), str(out_dir)], _env(out_dir, NVCC=nvcc)
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    running = {target: subprocess.Popen([*command, target], env=env, **pipes) for target in targets}
    logs = {target: process.communicate()[0] for target, process in running.items()}
    if any(process.returncode for process in running.values()):
        raise NativeBuildError("\n".join(logs.values()))
    return logs


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(f"{path.relative_to(root)}\0{path.stat().st_mode}\0".encode())
        digest.update(path.read_bytes() if path.is_file() else b"")
    return digest.hexdigest()


def elf_problems(library: Path) -> list[str]:
    symbols = [line.split()[-1] for line in _run("nm", "-D", "--defined-only", library).splitlines()]
    found = [f"foreign export {name}" for name in symbols or ["(none)"] if not name.startswith("ggf_")]
    found += re.findall(r"NEEDED.*cublas.*", _run("readelf", "-dW", library))
    stack = re.findall(r"GNU_STACK(?:\s+0x\w+){5}\s+([RWE]+)", _run("readelf", "-lW", library))
    return found + ([] if stack == ["RW"] else [f"stack flags {stack}"])


def source_problems(native_dir: Path) -> list[str]:
    """Checks that need no CUDA compiler."""
    header, script = (native_dir / "include" / "ggf_kquant.hpp").read_text(), (native_dir / "build.sh").read_text()
    units = [path.read_text() for path in sorted((native_dir / "cuda").glob("*.cu"))]
    text = "".join((header, *units, *(path.read_text() for path in (native_dir / "src").iterdir())))
    required = [(unit, '#include "ggf_kquant.hpp"') for unit in units]
    required += [(text, form) for _, form, _ in MMA_FORMS] + [(script, target) for target in CUDA_TARGETS]
    missing = [f"missing {needle}" for source, needle in required if needle not in source]
    return missing + [f"forbidden call {name}" for name in FORBIDDEN.findall(text)]


def _inspect_cuda(library: Path, target: str, log: str, cuobjdump: Path) -> CudaArtifact:
    kernels = _run(cuobjdump, "-ptx", library).split(".entry ")[1:]
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    clean = len(spills) == len(kernels) and set(spills) == {("0", "0")}
    found = elf_problems(library) + ([] if clean else [f"spills {spills} for {len(kernels)} kernels"])
    for name, form, counts in MMA_FORMS:
        bodies = [body for body in kernels if name in body.split("\n", 1)[0]]
        if len(bodies) != counts[CUDA_TARGETS.index(target)] or not all(form in body for body in bodies):
            found.append(f"{name} kernels lack {form}")
    found += ["device code calls a function"] * any(re.search(r"^\s*call\b", body, re.MULTILINE) for body in kernels)
    return CudaArtifact(target, hashlib.sha256(library.read_bytes()).hexdigest(), tuple(found))


def build_and_inspect(native_dir: Path, out_dir: Path, nvcc_search: str) -> BuildReport:
    """Build host and sanitizer binaries, plus every CUDA target when nvcc is on ``nvcc_search``."""
    before = tree_digest(native_dir)
    nvcc = shutil.which("nvcc", path=nvcc_search)
    targets = CUDA_TARGETS if nvcc else ()
    logs = build_targets(native_dir, out_dir, ("host", "sanitize", *targets), nvcc or "nvcc-absent")
    cuda = tuple(
        _inspect_cuda(out_dir / f"libggf_cuda_{target}.so", target, logs[target], Path(nvcc).with_name("cuobjdump"))
        for target in targets
    )
    host = out_dir / "libggf_host.so"
    problems = (*elf_problems(host), *source_problems(native_dir))
    state, not_performed = (ToolchainState.PRESENT, ()) if nvcc else (ToolchainState.ABSENT, CUDA_CHECKS)
    digests = before, tree_digest(native_dir)
    return BuildReport(host, out_dir / "ggf_abi_test", digests, problems, state, cuda, not_performed)


def run_sanitizer(executable: Path, mode: SanitizerMode) -> subprocess.CompletedProcess[str]:
    # Leak checking needs ptrace, which sandboxes deny. The suite counts heap requests itself.
    env = _env(executable.parent, ASAN_OPTIONS="detect_leaks=0")
    return subprocess.run([str(executable), mode], env=env, capture_output=True, text=True, check=False)
