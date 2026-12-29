"""Usage: setup.py bdist_wheel [--build-mode=cuda_v5_cmake|cuda_v5_nvcc]. Metadata stays in pyproject.toml."""

import shutil
import subprocess
import sys
import sysconfig
from enum import StrEnum, auto
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = "gguf_gemm"
NATIVE = f"{PACKAGE}.native"
SOURCE, BUILD = "native/v5", "native/v5/build"
CUDA_TARGETS = "sm_86;sm_89"
MIN_SETUPTOOLS = 77  # First release that accepts an SPDX license string.
NATIVE_FILES = ["*.sh", "v5/*", "cuda/*", "include/*", "src/*", "tests/*"]


def collect_bundle_assets(repo_root: Path = ROOT) -> tuple[tuple[Path, Path], ...]:
    patterns = [f"native/{pattern}" for pattern in NATIVE_FILES]
    patterns.extend([f"{BUILD}/libggf_v5.so", "comfyui_nodes/*.py"])
    return tuple(sorted(
        (source, source.relative_to(repo_root))
        for pattern in patterns
        for source in repo_root.glob(pattern)
        if source.is_file() and "__pycache__" not in source.relative_to(repo_root).parts
    ))


def copy_bundle_assets(repo_root: Path, build_lib: Path) -> list[str]:
    copied = []
    for source, relative in collect_bundle_assets(repo_root):
        destination = build_lib / PACKAGE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(str(destination))
    return copied


def make_build_py_with_assets(base_cmd: type, *, repo_root: Path | None = None) -> type:
    root = ROOT if repo_root is None else repo_root

    class BuildPyWithAssets(base_cmd):
        def run(self):
            super().run()
            if getattr(self, "build_lib", None):
                self._copied_assets = copy_bundle_assets(root, Path(self.build_lib))

        def get_outputs(self, include_bytecode: int = 1):
            get_outputs = getattr(super(), "get_outputs", None)
            outputs = get_outputs(include_bytecode=include_bytecode) if get_outputs is not None else []
            return list(dict.fromkeys([*outputs, *getattr(self, "_copied_assets", [])]))

    return BuildPyWithAssets


class PackageBuildMode(StrEnum):
    PYTHON_ONLY = auto()
    CUDA_V5_CMAKE = auto()
    CUDA_V5_NVCC = auto()


class BuildConfigError(RuntimeError):
    pass


def find_tool(name):
    return shutil.which(name) or shutil.which(name, path="/usr/local/cuda/bin")


def assemble_build_commands(mode, which, opt_level):
    if opt_level not in range(4):
        raise BuildConfigError(f"opt_level {opt_level} is outside 0..3")
    names = ("nvcc", "cmake") if mode is PackageBuildMode.CUDA_V5_CMAKE else ("nvcc",)
    nvcc, *cmake = tools = [which(name) for name in names]
    if None in tools:
        raise BuildConfigError(f"{mode} needs {' and '.join(names)}")
    archs = CUDA_TARGETS.replace("sm_", "")
    if cmake:
        defines = f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={archs}", f"-DGGF_OPT_LEVEL={opt_level}"
        return [[*cmake, "-S", SOURCE, "-B", BUILD, *defines], [*cmake, "--build", BUILD, "--parallel", "2"]]
    codes = [f"--generate-code=arch=compute_{arch},code=sm_{arch}" for arch in archs.split(";")]
    audit = f"--ptxas-options=--opt-level={opt_level},--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error"
    units = [f"{SOURCE}/ggf_v5_path_{path}.cu" for path in "ab"]
    flags = "-shared", "-std=c++20", "-Xcompiler", "-fPIC", f"--optimize={opt_level}", audit
    return [[nvcc, *flags, *codes, *units, "-o", f"{BUILD}/libggf_v5.so"]]


def build_setup_kwargs(
    mode=PackageBuildMode.PYTHON_ONLY, *, setuptools_version, build_py=object, which=find_tool, opt_level=3,
    execute=subprocess.run,
):
    """Maps native/ into the package, where torch_api finds the library."""
    if int(setuptools_version.split(".")[0]) < MIN_SETUPTOOLS:
        raise BuildConfigError(f"setuptools >= {MIN_SETUPTOOLS} is required, found {setuptools_version}")
    kwargs = {"packages": [PACKAGE, NATIVE], "package_dir": {"": "src", NATIVE: "native"}}
    if mode is PackageBuildMode.PYTHON_ONLY:
        return kwargs | {"package_data": {NATIVE: NATIVE_FILES}}
    commands = assemble_build_commands(mode, which, opt_level)

    class BuildCuda(build_py):
        def run(self):
            (ROOT / BUILD).mkdir(exist_ok=True)
            for command in commands:
                execute(command, cwd=ROOT, check=True)
            super().run()

    return kwargs | {
        "package_data": {NATIVE: [*NATIVE_FILES, "v5/build/libggf_v5.so"]},
        "cmdclass": {"build_py": BuildCuda},
        "options": {"bdist_wheel": {"plat_name": sysconfig.get_platform()}},  # not a pure wheel
    }


def main():
    import setuptools
    from setuptools.command.build_py import build_py

    flags = [arg for arg in sys.argv if arg.startswith("--build-mode=")]
    sys.argv = [arg for arg in sys.argv if arg not in flags]
    mode = PackageBuildMode(flags[-1].split("=")[1]) if flags else PackageBuildMode.PYTHON_ONLY
    assets_build_py = make_build_py_with_assets(build_py)
    kwargs = build_setup_kwargs(mode, setuptools_version=setuptools.__version__, build_py=assets_build_py)
    kwargs.setdefault("cmdclass", {"build_py": assets_build_py})
    setuptools.setup(**kwargs)


if __name__ == "__main__":
    main()
