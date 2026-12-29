from pathlib import Path

import setup
from gguf_gemm import native_verify, torch_api as api, v5_cuda_bridge
from test_pkg_comfyui_and_torch_api import Q4, Linear, assert_parity, tokens


class TorchLikeModule:
    def __init__(self, **children):
        self._modules = children

    def __getattr__(self, name):
        if name in self._modules:
            return self._modules[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name != "_modules" and name in self._modules:
            self._modules[name] = value
        else:
            super().__setattr__(name, value)

    def named_children(self):
        seen = set()
        for name, child in self._modules.items():
            if child is not None and id(child) not in seen:
                seen.add(id(child))
                yield name, child


def test_tied_linear_and_shared_container():
    original = Linear(Q4, bias=True)
    nested = Linear(Q4)
    block = TorchLikeModule(q4=nested)
    model = TorchLikeModule(q4=original, tied=original, optional=None, blk_a=block, blk_b=block)
    assert list(dict(model.named_children())) == ["q4", "blk_a"]

    handle = api.patch_gguf_dit(model)
    assert model.tied is model.q4
    assert isinstance(model.q4, api.IxiGGUFLinear)
    assert isinstance(block.q4, api.IxiGGUFLinear)
    assert set(handle.report.patched_paths) == {"q4", "tied", "blk_a.q4"}
    assert [(parent, name) for parent, name, _, _ in handle.sites] == [
        (model, "q4"), (model, "tied"), (block, "q4"),
    ]
    x = tokens(2, 3, 512)
    assert_parity(model.q4(x), original, x)
    assert_parity(model.tied(x), original, x)
    assert model.blk_a is model.blk_b is block
    assert model.optional is None

    api.unpatch_gguf_dit(handle)
    assert model.tied is model.q4 is original
    assert model.blk_a.q4 is model.blk_b.q4 is nested
    assert not handle.sites


def test_native_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkout = tmp_path / "checkout"
    site = tmp_path / "lib" / "site-packages" / setup.PACKAGE
    checkout_package = checkout / "src" / setup.PACKAGE
    for directory in (checkout / "native", site / "native", site.parents[1] / "native"):
        directory.mkdir(parents=True)
        (directory / "build.sh").touch()

    for module in (native_verify, v5_cuda_bridge):
        filename = Path(module.__file__).name
        assert module._resolve_native_root(checkout_package / filename) == checkout / "native"
        assert module._resolve_native_root(str(site / filename)) == site / "native"
    assert native_verify.source_problems(native_verify.NATIVE_DIR) == []


def test_manifest_covers_sdist_assets():
    lines = (setup.ROOT / "MANIFEST.in").read_text().splitlines()
    assert {
        "include LICENSE README.md",
        "recursive-include native *",
        "recursive-include comfyui_nodes *.py",
        "recursive-include benchmarks *.py",
        "global-exclude *.pyc __pycache__",
    } <= set(lines)


def test_build_py_bundles_assets_inside_package(tmp_path):
    kwargs = setup.build_setup_kwargs(setuptools_version="77.0.1", which=lambda _: None)
    assert "cmdclass" not in kwargs
    assets = setup.collect_bundle_assets()
    assert assets == tuple(sorted(assets))
    expected = {relative: source for source, relative in assets}
    assert Path("native/tests/ggf_abi_test.cpp") in expected
    assert Path("native/v5/build_v5.sh") in expected
    assert Path("native/build.sh") in expected
    node_paths = (setup.ROOT / "comfyui_nodes").glob("*.py")
    assert {path.relative_to(setup.ROOT) for path in node_paths} <= expected.keys()

    direct = tmp_path / "direct"
    assert setup.copy_bundle_assets(setup.ROOT, direct) == [
        str(direct / setup.PACKAGE / relative) for relative in expected
    ]

    class FakeBuildPy:
        build_lib = str(tmp_path / "build_lib")

        def run(self):
            self.ran = True

        def get_outputs(self, include_bytecode=1):
            output = Path(self.build_lib) / setup.PACKAGE / "native/build.sh"
            return [str(output)] if include_bytecode else []

    command = setup.make_build_py_with_assets(FakeBuildPy, repo_root=setup.ROOT)()
    command.run()
    assert command.ran
    build_lib = Path(command.build_lib)
    outputs = {str(build_lib / setup.PACKAGE / relative) for relative in expected}
    for relative, source in expected.items():
        assert (build_lib / setup.PACKAGE / relative).read_bytes() == source.read_bytes()
    assert set(build_lib.iterdir()) == {build_lib / setup.PACKAGE}
    assert len(command.get_outputs()) == len(outputs)
    assert set(command.get_outputs()) == set(command.get_outputs(include_bytecode=0)) == outputs
