import importlib.util
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import gguf_gemm as pkg
from gguf_gemm import gguf_layout as gl, oracle, torch_api as api
from gguf_gemm.comfy_dropin import FORWARD

REPO = Path(__file__).resolve().parents[1]
Q4, Q5, Q6, Q8 = gl.GgmlType.Q4_K, gl.GgmlType.Q5_K, gl.GgmlType.Q6_K, gl.GgmlType.Q8_0
CUDA, NUMPY = api.ExecutionBackend
SAFE, EXACT, _, LORA, QUANT, MISALIGNED, STRIDED, DTYPE, NO_LIB = api.LayerRoute
Config, N = api.OutlierSafeConfig, 16
rejected = partial(pytest.raises, api.PatchError)


class GGMLTensor(np.ndarray):
    pass


class Module:
    def named_children(self):
        return [(k, v) for k, v in vars(self).items() if isinstance(v, (Module, api.IxiGGUFLinear))]

    def named_modules(self, prefix=""):
        yield prefix, self
        for name, child in self.named_children():
            yield from child.named_modules(f"{prefix}.{name}".lstrip("."))


class Linear(Module):
    """GGMLOps.Linear with a forward that only records the call."""

    def __init__(self, kind, k=512, bias=False, lora=()):
        width = gl.layout_for(kind).block_weights
        self.weight = np.frombuffer(gl.seeded_matrix(kind, N, k - k % width, 5), np.uint8).view(GGMLTensor)
        self.weight.tensor_type, self.weight.tensor_shape, self.weight.patches = kind, (N, k), lora
        self.bias = np.linspace(-3, 3, N, dtype=np.float32).view(GGMLTensor) if bias else None
        self.in_features, self.out_features = k, N

    def forward_ggml_cast_weights(self, x):
        return "original", self, x

    def __call__(self, x):
        return self.forward_ggml_cast_weights(x)


class ModelPatcher:
    def __init__(self, model, patches=(), object_patches=()):
        self.model, self.patches, self.object_patches = model, dict(patches), dict(object_patches)

    def clone(self):
        return ModelPatcher(self.model, self.patches, self.object_patches)

    def add_object_patch(self, name, value):
        self.object_patches[name] = value

    def load(self):
        modules = dict(self.model.named_modules())
        for key, value in self.patches.items():
            modules[key.removesuffix(".weight")].weight.patches = value
        for key, value in self.object_patches.items():
            setattr(modules[key.removesuffix(f".{FORWARD}")], FORWARD, value)


def tree(layers):
    root = Module()
    for path, layer in layers.items():
        node, (*parents, leaf) = root, path.split(".")
        for name in parents:
            node = vars(node).setdefault(name, Module())
        setattr(node, leaf, layer)
    return root


def tokens(*shape, dtype=np.float32):
    x = np.random.default_rng(3).standard_normal(shape).astype(dtype)
    x[..., 5] *= 30  # an outlier channel
    return x


def assert_parity(y, layer, x):
    kind, (n, k) = layer.weight.tensor_type, layer.weight.tensor_shape
    exact = oracle.path_a_reference(np.asarray(layer.weight), kind, n, k, x.reshape(-1, k)).T.reshape(*x.shape[:-1], n)
    exact = exact if layer.bias is None else exact + np.asarray(layer.bias)
    assert (y.shape, y.dtype) == (exact.shape, x.dtype)
    assert kind != Q8 or oracle.compare_outputs(y, exact).passes_path_a
    assert np.linalg.norm(y - exact) <= 0.015 * np.linalg.norm(exact)


def assert_original(layer, x, original=None):
    name, called, seen = layer(x)
    assert name == "original" and called is (original or layer) and seen is x


def exercise_nodes(pack):
    """Also runs in a subprocess, on a renamed copy of the node folder."""
    nodes = pack.NODE_CLASS_MAPPINGS
    config_node, patcher_node = nodes["IxiGGUFOutlierSafeConfig"], nodes["IxiGGUFDiTGEMMPatcher"]
    assert set(nodes) == set(pack.NODE_DISPLAY_NAME_MAPPINGS) and len(nodes) == 2
    defaults = {name: spec[1]["default"] for name, spec in config_node.INPUT_TYPES()["required"].items()}
    (config,), inputs = getattr(config_node(), config_node.FUNCTION)(**defaults), patcher_node.INPUT_TYPES()
    assert config == Config()
    assert (*config_node.RETURN_TYPES, *patcher_node.RETURN_TYPES) == ("IXAPTA_GGUF_CONFIG", "MODEL", "STRING")
    assert inputs["required"] == {"model": ("MODEL",)} and inputs["optional"]["config"] == config_node.RETURN_TYPES

    patch, mode = getattr(patcher_node(), patcher_node.FUNCTION), inputs["optional"]["backend_mode"][0][1]
    layers = {"blocks.0.q": Linear(Q4, bias=True), "blocks.0.k": Linear(Q8), "blocks.0.v": Linear(Q6)}
    model = ModelPatcher(tree(layers), {"blocks.0.v.weight": ["lora"]})
    patched, text = patch(model, config=config, backend_mode=mode)
    report, x = json.loads(text), tokens(2, 3, 512)
    assert report["layers"] == dict(zip(layers, (SAFE, EXACT, LORA)))
    assert report["routes"] == {SAFE: 1, EXACT: 1, LORA: 1} and not model.object_patches
    q, k, v = layers.values()
    assert_original(q, x)  # not loaded yet
    patched.load()
    assert_parity(q(x), q, x)
    assert_parity(k(x), k, x)
    assert_original(v, x)
    q.weight_function = ["late lora"]
    assert_original(q, x)
    for bad, reason in ((patched, "already patched"), (ModelPatcher(Module()), "no ComfyUI-GGUF")):
        with rejected(match=reason):
            patch(bad, backend_mode=mode)
    return report


def run_python(code, cwd, *path):
    code += "; print(*{'torch', 'comfy', 'gguf', 'comfyui_nodes'} & set(sys.modules), 'done')"
    env = {"PYTHONPATH": ":".join(map(str, path)), "CUDA_VISIBLE_DEVICES": ""}
    command = [sys.executable, "-B", "-c", f"import importlib, sys, {code}"]
    return subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout


def test_imports_stay_light(tmp_path):
    assert run_python("gguf_gemm.torch_api", tmp_path, REPO / "src") == "done\n"
    assert pkg.torch_api is api and pkg.__version__ == "0.1.0"
    sources = [path.read_text() for path in (REPO / "src").rglob("*.py")]
    assert sources and not any("ggf_gemm_launch" in text for text in sources)


def test_renamed_node_folder(tmp_path):
    shutil.copytree(REPO / "comfyui_nodes", tmp_path / "ComfyUI-renamed", ignore=shutil.ignore_patterns("__pycache__"))
    code = f"{Path(__file__).stem} as t; t.exercise_nodes(importlib.import_module('ComfyUI-renamed'))"
    assert run_python(code, tmp_path, REPO / "src", REPO / "tests") == "done\n"


@pytest.mark.parametrize(("change", "route"), [
    ({}, SAFE), ({"ggml_type": Q6}, SAFE), ({"ggml_type": Q8}, EXACT), ({"ggml_type": Q5}, QUANT),
    ({"ggml_type": None}, QUANT), ({"k": 0}, MISALIGNED), ({"k": 640}, MISALIGNED), ({"is_contiguous": False}, STRIDED),
    ({"has_lora_patches": True, "k": 640}, LORA), ({"backend_ready": False}, NO_LIB),
    ({"dtype_name": "torch.bfloat16"}, SAFE), ({"dtype_name": "float64"}, DTYPE),
    ({"config": Config(api.RoutingPreset.STRICT_EXACT_FP16)}, EXACT),
    ({"config": Config(api.RoutingPreset.FAST_INT8_ALL), "ggml_type": Q8}, SAFE),
])
def test_select_route(change, route):
    call = dict(ggml_type=Q4, k=512, has_lora_patches=False, is_contiguous=True, dtype_name="float16",
                config=Config(), backend_ready=True)
    assert api.select_v5_route(**call | change) is route


def test_config_is_validated():
    for bad in ({"preset": "fast"}, {"rms_threshold": float("nan")}, {"max_outlier_cols": 65}, {"min_tokens_m": True}):
        with rejected():
            Config(**bad)
    with rejected(match="thresholds"):
        api.open_engine(Config(rms_threshold=5.0), CUDA)


@pytest.mark.parametrize("tensor", ["weight", "bias"])
@pytest.mark.parametrize("slot", ["patches", "function", "lowvram_function"])
def test_lora_runs_the_original(tensor, slot):
    ops = type("Linear", (Linear,), {})
    handle, layer = api.patch_comfyui_ggml_ops(ops), ops(Q4, bias=True)
    owner, name = (getattr(layer, tensor), slot) if slot == "patches" else (layer, f"{tensor}_{slot}")
    setattr(owner, name, ["lora"])
    assert_original(layer, tokens(4, 512))
    assert handle.route_counts == {LORA: 1}


def test_comfyui_class_patch(tmp_path):
    original, inherited = vars(Linear)[FORWARD], type("Inherited", (Linear,), {})
    handle = api.patch_comfyui_ggml_ops(Linear)
    with rejected(match="already patched"):
        api.patch_comfyui_ggml_ops(inherited)
    for kind in (Q4, Q6, Q8):
        layer, x = Linear(kind, bias=True), tokens(2, 4, 512, dtype=np.float16)
        assert_parity(layer(x), layer, x)
    assert handle.route_counts == {SAFE: 2, EXACT: 1}
    api.unpatch_comfyui_ggml_ops(Linear)
    with rejected(match="not patched"):
        api.unpatch_comfyui_ggml_ops(Linear)
    handle = api.patch_comfyui_ggml_ops(inherited, backend=CUDA, native_library=tmp_path / "missing.so")
    assert_original(inherited(Q4), tokens(4, 512))
    assert handle.route_counts == {NO_LIB: 1}
    api.unpatch_comfyui_ggml_ops(inherited)
    assert vars(Linear)[FORWARD] is original and FORWARD not in vars(inherited)


def test_linear_and_thresholds():
    layer, x = Linear(Q4, k=1024), tokens(8, 1024)

    def linear(**config):
        return api.IxiGGUFLinear(layer.weight, Q4, 1024, N, engine=api.open_engine(Config(**config), NUMPY))

    # One allowed column splits off the outlier. With none, or with too few tokens, the call takes Path A.
    split, exact, few = linear(max_outlier_cols=1)(x), linear(max_outlier_cols=0)(x), linear(min_tokens_m=9)(x)
    for y in (linear()(x), split, exact):
        assert_parity(y, layer, x)
    assert np.array_equal(exact, few) and not np.array_equal(exact, split)
    with rejected(match="no original"):
        linear()(x.astype(np.float64))
    with pytest.raises(api.v5.V5BridgeError, match="bad_shape"):
        linear()(x[:, :512].copy())


@pytest.mark.parametrize("names", [
    ("blocks.0.self_attn.q", "blocks.0.self_attn.k", "blocks.1.ffn.0", "blocks.1.ffn.2", "head.head"),
    ("double_blocks.0.img_attn.qkv", "double_blocks.0.txt_mlp.2", "single_blocks.0.linear1", "img_in", "txt_in"),
])
def test_dit_trees(names):
    layers = Linear(Q4), Linear(Q6, bias=True), Linear(Q8, bias=True), Linear(Q4, lora=["lora"]), Linear(Q8, k=544)
    model = tree(dict(zip(names, layers)))
    handle = api.patch_gguf_dit(model)
    assert handle.report.patched_paths == dict(zip(names, (SAFE, SAFE, EXACT)))
    assert handle.report.delegated_paths == dict(zip(names[3:], (LORA, MISALIGNED)))
    with rejected(match="already patched"):
        api.patch_gguf_dit(model)
    for parent, name, original, _ in handle.sites:
        linear = getattr(parent, name)
        for x in (tokens(6, 512), tokens(2, 3, 512, dtype=np.float16)):
            assert_parity(linear(x), original, x)
        linear.weight_function = ["late lora"]
        assert_original(linear, x, original)
    api.unpatch_gguf_dit(handle)
    modules = dict(model.named_modules())
    assert all(modules[name] is layer for name, layer in zip(names, layers))
    with rejected(match="already restored"):
        api.unpatch_gguf_dit(handle)


def test_dit_rejections_change_nothing():
    good, odd = Linear(Q4), Linear(Q8, k=544)
    model = tree({"a.q": good, "a.tied": good, "a.odd": odd})
    with rejected(match="a.odd: fallback_misaligned_k"):
        api.patch_gguf_dit(model, unaligned_policy=api.UnalignedLayerPolicy.REJECT)
    with rejected(match="no eligible layers"):
        api.patch_gguf_dit(tree({"a.odd": odd}))
    assert model.a.q is good
    handle = api.patch_gguf_dit(model, target_suffixes=["q", "tied"])
    assert model.a.q is model.a.tied is not good
    model.a.q = odd
    with rejected(match="replaced"):
        api.unpatch_gguf_dit(handle)


def test_activation_witness(tmp_path):
    from comfyui_nodes import gguf_dit_gemm_nodes as nodes

    (config,) = nodes.IxiGGUFOutlierSafeConfig().build_config("strict_exact_fp16", 3.5, 9.0, 64)
    for name in ("a.json", "b.json"):
        _, strict = nodes.IxiGGUFDiTGEMMPatcher().patch_model(ModelPatcher(tree({"q": Linear(Q4)})), config, NUMPY)
        handle = api.patch_gguf_dit(tree({"q": Linear(Q4), "k": Linear(Q8)}))
        facts = [json.loads(strict)["layers"], handle.report.patched_paths, exercise_nodes(nodes)]
        (tmp_path / name).write_text(json.dumps(facts, sort_keys=True))
    assert facts[:2] == [{"q": EXACT}, {"q": SAFE, "k": EXACT}]
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_setup_modes(tmp_path):
    spec = importlib.util.spec_from_file_location("ixapta_setup", REPO / "setup.py")
    setup, ran = importlib.util.module_from_spec(spec), []
    spec.loader.exec_module(setup)
    refused = partial(pytest.raises, setup.BuildConfigError)
    Mode, plain = setup.PackageBuildMode, setup.build_setup_kwargs(setuptools_version="77.0.1", which=lambda name: None)
    ((native, patterns),) = plain["package_data"].items()
    packed = {path for pattern in patterns for path in (REPO / plain["package_dir"][native]).glob(pattern)}
    assert {path for path in (REPO / "native/v5").iterdir() if path.is_file()} <= packed
    assert native in plain["packages"] and "cmdclass" not in plain

    (tmp_path / "native/v5").mkdir(parents=True)
    setup.ROOT = tmp_path
    build = partial(
        setup.build_setup_kwargs, setuptools_version="80.9.0", which="/bin/{}".format, opt_level=2,
        build_py=type("build_py", (), {"run": lambda self: ran.append("build_py")}),
        execute=lambda command, cwd, check: ran.append((" ".join(command), cwd, check)),
    )
    for mode, expected in (
        (Mode.CUDA_V5_CMAKE, ("/bin/cmake", "-DCMAKE_CUDA_ARCHITECTURES=86;89", "-DGGF_OPT_LEVEL=2", "--build")),
        (Mode.CUDA_V5_NVCC, ("/bin/nvcc", "code=sm_86", "code=sm_89", "--opt-level=2", "native/v5/build/libggf_v5.so")),
    ):
        ran.clear()
        kwargs = build(mode)
        kwargs["cmdclass"]["build_py"]().run()
        *commands, last = ran
        assert last == "build_py" and {command[1:] for command in commands} == {(tmp_path, True)}
        assert all(part in " ".join(command[0] for command in commands) for part in expected)
        assert "v5/build/libggf_v5.so" in kwargs["package_data"][native]
        with refused(match="needs nvcc"):
            build(mode, which=lambda name: None)
        with refused(match="opt_level"):
            build(mode, opt_level=4)
    for mode in Mode:
        with refused(match="setuptools >= 77"):
            build(mode, setuptools_version="76.1.0")


def test_license():
    text = (REPO / "LICENSE").read_text()
    for part in ("MIT License", "Permission is hereby granted, free of charge", 'THE SOFTWARE IS PROVIDED "AS IS"'):
        assert part in text
