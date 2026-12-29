"""Offline launch verification from checkout through an isolated wheel installation."""

import base64
import csv
import inspect
import json
import os
import random
import runpy
import shutil
import struct
import subprocess
import sys
import sysconfig
import tomllib
from collections import Counter
from email import message_from_bytes
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import comfyui_nodes as checkout_nodes
from gguf_gemm import gguf_layout as gl

ROOT = Path(__file__).resolve().parents[1]
SEED = 8082026


def run(tmp_path, argv, timeout=20, **extra):
    # Start with a clean environment, including for ensurepip's subprocesses.
    env = dict(
        PATH=os.environ.get("PATH", os.defpath), HOME=str(tmp_path / "home"), TMPDIR=str(tmp_path / "tmp"),
        XDG_CACHE_HOME=str(tmp_path / "cache"), LANG="C.UTF-8", CUDA_VISIBLE_DEVICES="",
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1", UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
        PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1", PIP_CONFIG_FILE=os.devnull,
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1",
    )
    return subprocess.run(argv, cwd=tmp_path, env=env | extra, capture_output=True, check=True, timeout=timeout)


def check_sanitizers(tmp_path):
    compiler = shutil.which("g++")
    assert compiler and Path(compiler).is_absolute()
    native = ROOT / "native"
    binary = tmp_path / "ggf_abi_test"
    run(tmp_path, [
        compiler, "-std=c++20", "-O2", "-g", "-ffp-contract=off", "-fno-omit-frame-pointer",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-pie", "-no-pie",
        f"-I{native}/include", native / "src/ggf_abi.cpp", native / "src/ggf_host_ref.cpp",
        native / "tests/ggf_abi_test.cpp", "-o", binary,
    ])
    symbols = run(tmp_path, ["nm", "-D", "--undefined-only", binary]).stdout
    assert b"__asan_report_load" in symbols and b"__ubsan_handle_" in symbols
    normal = run(tmp_path, [binary])
    assert (normal.returncode, normal.stderr) == (0, b"")
    assert normal.stdout == b"combos=12 rejections=21 heap_growth_bytes=0\n"
    with pytest.raises(subprocess.CalledProcessError) as caught:
        run(tmp_path, [binary, "oob"])
    fault = caught.value
    assert fault.returncode != 0
    diagnostic = "ERROR: AddressSanitizer: heap-buffer-overflow"
    lines = fault.stderr.decode().splitlines()
    reports = [line for line in lines if diagnostic in line]
    assert reports and b"READ of size" in fault.stderr
    return {"exit": normal.returncode, "stdout": normal.stdout.decode(), "stderr": normal.stderr.decode(),
            "oob_exit": fault.returncode, "oob": reports[0]}


BUILD_WHEEL = """
import sys
from pip._vendor.distlib.wheel import Wheel
name, stage, output = sys.argv[1:]
wheel = Wheel(name)
wheel.dirname = output
wheel.build({"purelib": str(stage)}, tags={"pyver": ["py3"]})
"""


def check_wheel(wheel, sources, info, fields, dependencies):
    wheel_record = f"{info}/RECORD"
    expected = set(sources) | {wheel_record, f"{info}/METADATA", f"{info}/WHEEL"}
    with ZipFile(wheel) as archive:
        assert sorted(archive.namelist()) == sorted(expected)
        rows = list(csv.reader(archive.read(wheel_record).decode().splitlines(), strict=True))
        assert sorted(row[0] for row in rows) == sorted(expected)
        for name, digest, size in rows:
            contents = archive.read(name)
            if name == wheel_record:
                assert (digest, size) == ("", "")
            else:
                encoded = base64.urlsafe_b64encode(sha256(contents).digest()).rstrip(b"=")
                assert digest == "sha256=" + encoded.decode("ascii")
                assert size == str(len(contents))
            if name in sources:
                assert contents == sources[name].read_bytes()
        pkg_info = message_from_bytes(archive.read(f"{info}/METADATA"))
        for key, value in fields.items():
            assert pkg_info.get_all(key) == [value]
        assert pkg_info.get_all("Requires-Dist") == dependencies
        manifest_info = message_from_bytes(archive.read(f"{info}/WHEEL"))
        assert manifest_info["Wheel-Version"].startswith("1.")
        assert manifest_info["Root-Is-Purelib"] == "true"
        assert manifest_info.get_all("Tag") == ["py3-none-any"]


def install_wheel(tmp_path, target):
    tools = tmp_path / "tools"
    run(tmp_path, [sys.executable, "-B", "-I", "-m", "venv", str(tools)])
    tool_python = tools / "bin/python"
    stage, output = tmp_path / "stage", tmp_path / "dist"
    output.mkdir()
    setup = SimpleNamespace(**runpy.run_path(str(ROOT / "setup.py")))
    src = ROOT / "src"
    sources = {}
    for path in (src / setup.PACKAGE).rglob("*.py"):
        if "__pycache__" not in path.parts:
            name = path.relative_to(src).as_posix()
            sources[name] = path
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / name)
    assets = {f"{setup.PACKAGE}/{rel}": path for path, rel in setup.collect_bundle_assets(ROOT)}
    copied = setup.copy_bundle_assets(ROOT, stage)
    assert sorted(copied) == sorted(str(stage / name) for name in assets)
    sources.update(assets)
    assert {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()} == sources.keys()
    for name, source in sources.items():
        assert (stage / name).read_bytes() == source.read_bytes()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dist = project["name"].replace("-", "_") + "-" + project["version"]
    info = f"{dist}.dist-info"
    (stage / info).mkdir()
    fields = {
        "Metadata-Version": "2.1", "Name": project["name"], "Version": project["version"],
        "Summary": project["description"], "Requires-Python": project["requires-python"],
        "License": project["license"],
    }
    lines = [f"{key}: {value}" for key, value in fields.items()]
    lines.extend(f"Requires-Dist: {dep}" for dep in project["dependencies"])
    (stage / info / "METADATA").write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    sources[f"{info}/LICENSE"] = ROOT / "LICENSE"
    shutil.copyfile(ROOT / "LICENSE", stage / info / "LICENSE")
    run(tmp_path, [tool_python, "-B", "-I", "-c", BUILD_WHEEL, dist, stage, output])
    wheel, = output.glob("*.whl")
    assert wheel.name == f"{dist}-py3-none-any.whl"
    check_wheel(wheel, sources, info, fields, project["dependencies"])

    target.mkdir()
    assert not any(target.iterdir())
    run(tmp_path, [
        tool_python, "-B", "-I", "-m", "pip", "install", "--no-index", "--no-deps", "--no-build-isolation",
        "--no-cache-dir", "--no-compile", "--disable-pip-version-check", "--target", str(target), str(wheel),
    ])
    for name, source in sources.items():
        assert (target / name).read_bytes() == source.read_bytes()
    return {"filename": wheel.name, "sha256": sha256(wheel.read_bytes()).hexdigest(), "assets": len(assets)}


def check_gguf():
    rng = random.Random(SEED)
    rejected, decoded = Counter(), Counter()

    def reject(label, data, expected):
        assert len(data) <= 8192
        with pytest.raises(expected) as caught:
            gl.validate_gguf_v3(data)
        # Overflow must be diagnosed before even trying to access the payload.
        assert caught.type is expected, label
        rejected[label] += 1

    for kind in (12, 13, 14, 8):
        width = 32 if kind == 8 else 256
        for i, length in enumerate((1, rng.randint(2, 31), 32, 64)):
            n, k = rng.randint(1, 5), width * rng.randint(1, 4)
            offset = i * 32
            payload = gl.seeded_matrix(kind, n, k, rng.getrandbits(32))
            prefix = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, length) + b"w" * length
            rank = len(prefix)
            header = prefix + struct.pack("<IQQIQ", 2, k, n, kind, offset)
            base = len(header) + (-len(header) % 32)
            data = header.ljust(base + offset, b"\0") + payload
            padded = data + rng.randbytes(7)
            assert len(padded) <= 8192
            for blob in (data, padded):
                view, stored, rows, cols = gl.validate_gguf_v3(blob)
                assert (stored, rows, cols) == (kind, n, k)
                assert view.obj is blob and view == payload
                assert gl.validate_encoded(view, stored, rows, cols).tobytes() == payload
                result = gl.decode_matrix(view, stored, rows, cols)
                assert result.shape == (n, k) and result.dtype == np.float32
                assert result.tobytes() == gl.decode_matrix(payload, kind, n, k).tobytes()
                decoded[stored.name] += 1
            with pytest.raises(gl.TruncatedBufferError):
                gl.validate_encoded(payload[:-1], kind, n, k)
            with pytest.raises(gl.BufferSizeError) as over:
                gl.validate_encoded(payload + b"\0", kind, n, k)
            assert over.type is gl.BufferSizeError

            reject("prefix", data[:rng.randrange(24)], gl.TruncatedBufferError)
            reject("descriptor", data[:rng.randrange(24, len(header))], gl.TruncatedBufferError)
            reject("payload", data[:-rng.randint(1, len(payload))], gl.TruncatedBufferError)
            # Mutate one little-endian field at a time in an otherwise valid file.
            cases = {
                "magic": (0, "4s", b"GGuF", gl.GgufLayoutError),
                "version": (4, "I", rng.choice((0, 1, 2, 4, 255)), gl.GgufLayoutError),
                "tensors": (8, "Q", rng.choice((0, 2, 2**63)), gl.GgufLayoutError),
                "kv": (16, "Q", rng.randint(1, 2**64 - 1), gl.GgufLayoutError),
                "empty_name": (24, "Q", 0, gl.FieldRangeError),
                "long_name": (24, "Q", rng.choice((65, 8192, 2**64 - 1)), gl.FieldRangeError),
                "rank": (rank, "I", rng.choice((0, 1, 3, 4, 255)), gl.GgufLayoutError),
                "zero_k": (rank + 4, "Q", 0, gl.BufferSizeError),
                "zero_n": (rank + 12, "Q", 0, gl.BufferSizeError),
                "alignment": (rank + 4, "Q", k - rng.randrange(1, width), gl.MisalignedRowError),
                "type": (rank + 20, "I", rng.choice((0, 1, 2, 255)), gl.UnsupportedTypeError),
                "unaligned_offset": (rank + 24, "Q", offset + rng.randint(1, 31), gl.BufferSizeError),
                "outside": (rank + 24, "Q", 8192 + offset, gl.TruncatedBufferError),
                "k_limit": (rank + 4, "Q", 2**63, gl.BufferSizeError),
                "n_limit": (rank + 12, "Q", 2**63, gl.BufferSizeError),
                "product_limit": (rank + 12, "Q", 2**63 // k + 1, gl.BufferSizeError),
                "offset_limit": (rank + 24, "Q", 2**63, gl.BufferSizeError),
                "start_limit": (rank + 24, "Q", 2**63 - 32, gl.BufferSizeError),
                "end_limit": (rank + 24, "Q", 2**63 - base - 32, gl.BufferSizeError),
            }
            if kind == 8:  # 34 bytes per 32 elements can overflow even when N*K fits.
                cases["byte_limit"] = (rank + 12, "Q", (2**63 - 1) // k, gl.BufferSizeError)
            for label, (position, fmt, value, error) in cases.items():
                changed = bytearray(data + bytes(31))  # Even an unaligned offset has room.
                struct.pack_into("<" + fmt, changed, position, value)
                reject(label, changed, error)

    assert set(decoded) == {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}
    assert set(rejected) == {
        "prefix", "descriptor", "payload", "magic", "version", "tensors", "kv", "empty_name", "long_name",
        "rank", "zero_k", "zero_n", "alignment", "type", "unaligned_offset", "outside", "k_limit", "n_limit",
        "product_limit", "byte_limit", "offset_limit", "start_limit", "end_limit",
    }
    assert rejected.total() >= 256 and min(rejected.values()) > 0
    with pytest.raises(gl.BufferSizeError):
        gl.validate_gguf_v3(np.zeros(32, dtype=np.float32))
    with pytest.raises(gl.BufferSizeError):
        gl.validate_gguf_v3(memoryview(bytes(128))[::2])
    return {"seed": SEED, "rejections": rejected, "round_trips": decoded}


def check_bridge(t, iterations, barrier=None):
    import numpy as np
    from gguf_gemm import gguf_layout as gl, v5_cuda_bridge as v5

    path = v5.V5Path.PATH_A_FP16
    workspace = [v5.compute_v5_workspace_bytes(p, 1, 2, 256, 4194304, 1)
                 for p in (path, v5.V5Path.PATH_B_INT8)]
    assert workspace == [0, 512]
    raw = b"".join(struct.pack("<e32b", 1.0, *([code] * 32)) * 8 for code in (1, -2))
    weights = bytearray(raw)
    x = np.full((1, 256), t, dtype=np.float32)
    before = x.tobytes()
    assert gl.validate_encoded(weights, 8, 2, 256).tobytes() == raw
    header = struct.pack("<4sIQQQ1sIQQIQ", b"GGUF", 3, 1, 0, 1, b"w", 2, 256, 2, 8, 0)
    matrix = gl.decode_matrix(*gl.validate_gguf_v3(header.ljust(96, b"\0") + raw))
    assert np.all(matrix[0] == 1) and np.all(matrix[1] == -2)
    outputs = []
    for _ in range(iterations):
        if barrier is not None:
            barrier.wait()
        y = v5.v5_gemm_reference_np(path, 8, weights, x, 2, 256)
        if barrier is not None:
            barrier.wait()  # A reused output buffer would now contain another worker's result.
        assert y.dtype == np.float16 and y.shape == (1, 2)
        assert y.tolist() == [[256 * t, -512 * t]]
        assert x.tobytes() == before and weights == raw
        outputs.append(y[0].tolist())
    return {"workspace": workspace, "outputs": outputs}


def check_faults():
    import numpy as np
    import pytest
    from gguf_gemm import v5_cuda_bridge as v5

    path = v5.V5Path.PATH_A_FP16
    faults = []
    for m, n, k in ((0, 2, 256), (1, -1, 256), (1, 2, 0), (1, 2, 224)):
        expected = v5.V5Fault.BAD_SHAPE if min(m, n, k) <= 0 else v5.V5Fault.BAD_ALIGNMENT
        x = np.ones((m, k), dtype=np.float32)
        with pytest.raises(v5.V5BridgeError) as gemm:
            v5.v5_gemm_reference_np(path, 8, bytes(544), x, n, k)
        with pytest.raises(v5.V5BridgeError) as workspace:
            v5.compute_v5_workspace_bytes(path, m, n, k, 4194304, 1)
        assert gemm.value.fault is expected and workspace.value.fault is expected
        faults.append(gemm.value.fault.name)
    return faults


def installed_nodes(target):
    import gguf_gemm as pkg
    from gguf_gemm import comfyui_nodes as nodes
    from gguf_gemm.comfyui_nodes import gguf_dit_gemm_nodes as impl

    package = target / pkg.__name__
    assert pkg.__version__ == "0.1.0"
    origins = {}
    for module in (pkg, pkg.gguf_layout, pkg.v5_cuda_bridge, pkg.native_verify, pkg.torch_api, nodes, impl,
                   pkg.comfy_dropin, pkg.native_abi, pkg.oracle, pkg.release_gate, pkg.shape_catalog,
                   pkg.bench_contract, pkg.workspace):
        path = Path(module.__file__).resolve()
        assert path.is_file() and path.is_relative_to(package)
        origins[module.__name__] = str(path.relative_to(target))
    native = pkg.native_verify.NATIVE_DIR.resolve()
    assert native == package / "native"
    assert pkg.v5_cuda_bridge.NATIVE_V5_DIR.resolve() == native / "v5"
    for name in ("build.sh", "include/ggf_gemm.h", "include/ggf_kquant.hpp", "src/ggf_abi.cpp",
                 "src/ggf_host_ref.cpp", "tests/ggf_abi_test.cpp", "cuda/ggf_gemm_fp16acc.cu",
                 "cuda/ggf_gemm_w4a8.cu", "v5/build_v5.sh", "v5/ggf_v5_path_a.cu", "v5/ggf_v5_path_b.cu",
                 "v5/CMakeLists.txt", "v5/ggf_v5_common.cuh"):
        assert (native / name).is_file()

    classes = dict(nodes.NODE_CLASS_MAPPINGS)
    display = dict(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    assert classes == impl.NODE_CLASS_MAPPINGS and display == impl.NODE_DISPLAY_NAME_MAPPINGS
    assert classes.keys() == display.keys() == {"IxiGGUFOutlierSafeConfig", "IxiGGUFDiTGEMMPatcher"}
    instances = {}
    for key, cls in classes.items():
        assert cls is getattr(impl, key)
        instances[key] = cls()
        assert type(instances[key]) is cls
    built = instances["IxiGGUFOutlierSafeConfig"].build_config("outlier_safe_default", 3.5, 9.0, 64)
    assert built == (pkg.torch_api.OutlierSafeConfig(),)
    config, = built
    assert config.preset is pkg.torch_api.RoutingPreset.OUTLIER_SAFE_DEFAULT
    assert config.thresholds == (3.5, 9.0, 64)
    report = {"origins": origins, "version": pkg.__version__, "node_keys": sorted(classes),
              "display": display, "preset": config.preset, "thresholds": config.thresholds}
    return report, instances


def serial_probe(target):
    report, _ = installed_nodes(target)
    return {"package": report, "bridge": [check_bridge(t, 1) for t in range(1, 9)], "faults": check_faults()}


def concurrent_probe(target):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(8, timeout=5)

    def worker(t):
        barrier.wait()  # All threads must exist before the first product import.
        report, nodes = installed_nodes(target)
        return threading.get_ident(), report, nodes, check_bridge(t, 16, barrier)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, t) for t in range(1, 9)]
        results = [future.result(timeout=8) for future in futures]

    threads, reports, instances, checks = zip(*results)
    assert len(set(threads)) == 8
    assert all(report == reports[0] for report in reports)
    assert len({id(node) for pair in instances for node in pair.values()}) == 16
    for pair in instances:
        for key, node in pair.items():
            assert type(node) is type(instances[0][key])
    calls = sum(len(check["outputs"]) for check in checks)
    assert calls == 128
    return {"workers": len(set(threads)), "calls": calls, "package": reports[0], "bridge": checks}


def probe_install(tmp_path, target, entry):
    # Send only test functions. Their ordinary product imports run under -S in the child.
    functions = (installed_nodes, check_bridge, check_faults, entry)
    probe = "import json, struct, sys\nfrom pathlib import Path\n"
    probe += "\n".join(inspect.getsource(fn) for fn in functions)
    probe += f"\nprint(json.dumps({entry.__name__}(Path(sys.argv[1]).resolve())))\n"
    search = os.pathsep.join((str(target), sysconfig.get_path("purelib")))
    result = run(tmp_path, [sys.executable, "-B", "-S", "-P", "-c", probe, str(target)],
                 timeout=12, PYTHONPATH=search)
    return json.loads(result.stdout)


def test_packaging_release(tmp_path):
    assert Path(gl.__file__).resolve().is_relative_to(ROOT / "src")
    assert Path(checkout_nodes.__file__).resolve() == ROOT / "comfyui_nodes/__init__.py"
    (tmp_path / "home").mkdir()
    (tmp_path / "tmp").mkdir()
    target = tmp_path / "installed"
    gguf = check_gguf()
    bridge = [check_bridge(t, 1) for t in range(1, 9)]
    faults = check_faults()
    sanitizer = check_sanitizers(tmp_path)
    wheel = install_wheel(tmp_path, target)
    serial = probe_install(tmp_path, target, serial_probe)
    package = serial["package"]
    assert package["node_keys"] == sorted(checkout_nodes.NODE_CLASS_MAPPINGS)
    assert package["display"] == checkout_nodes.NODE_DISPLAY_NAME_MAPPINGS == {
        "IxiGGUFOutlierSafeConfig": "Ixapta GGUF Outlier-Safe Config",
        "IxiGGUFDiTGEMMPatcher": "Ixapta GGUF DiT GEMM Patcher",
    }
    original = checkout_nodes.NODE_CLASS_MAPPINGS["IxiGGUFOutlierSafeConfig"]()
    config, = original.build_config("outlier_safe_default", 3.5, 9.0, 64)
    assert package["thresholds"] == list(config.thresholds) and package["preset"] == config.preset
    assert serial["bridge"] == bridge and serial["faults"] == faults
    concurrent = probe_install(tmp_path, target, concurrent_probe)
    assert concurrent["package"] == package
    assert concurrent["workers"] == 8 and concurrent["calls"] == 128
    for observed, expected in zip(concurrent["bridge"], bridge, strict=True):
        assert observed["workspace"] == expected["workspace"]
        assert observed["outputs"] == expected["outputs"] * 16

    witness = {"sanitizer": sanitizer, "wheel": wheel, "installed": package, "gguf": gguf,
               "bridge": bridge, "faults": faults, "workers": concurrent["workers"], "calls": concurrent["calls"]}
    (tmp_path / "packaging_release_witness.json").write_text(json.dumps(witness, sort_keys=True), encoding="utf-8")
    saved = (tmp_path / "packaging_release_witness.json").read_text(encoding="utf-8")
    assert saved and json.loads(saved) == witness
