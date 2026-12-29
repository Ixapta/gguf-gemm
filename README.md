<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# gguf-gemm

A CUDA matrix multiply for the linear layers of GGUF-quantized diffusion transformers. It reads packed Q4_K, Q6_K
and Q8_0 blocks directly and never writes a dequantized weight matrix to VRAM. It works with ComfyUI-GGUF and PyTorch
on RTX 30 series (sm_86) and RTX 40 series or L4 (sm_89) GPUs.

## Benchmarks

Speedup of one linear layer, as baseline time divided by our time, over Wan 2.2 and Flux layer sizes in three formats:

| GPU | Baseline | Min | Median | Max | Wins |
|---|---|---|---|---|---|
| RTX 3090 (sm_86) | city96/ComfyUI-GGUF | 1.37x | 1.76x | 2.54x | 42/42 |
| RTX 3090 (sm_86) | city96/ComfyUI-GGUF, outlier-safe | 1.27x | 1.71x | 2.44x | 42/42 |
| RTX 3090 (sm_86) | Fast-CUDA-Dequant+cuBLAS | 1.27x | 1.59x | 2.16x | 42/42 |
| RTX 3090 (sm_86) | Dense FP16 cuBLAS | 1.24x | 1.58x | 2.18x | 42/42 |
| L4 (sm_89) | city96/ComfyUI-GGUF | 1.26x | 1.58x | 2.52x | 45/45 |
| L4 (sm_89) | Fast-CUDA-Dequant+cuBLAS | 1.22x | 1.42x | 1.76x | 45/45 |
| L4 (sm_89) | Dense FP16 cuBLAS | 0.89x | 1.31x | 1.61x | 43/45 |

- **The package runs the outlier-safe path**, so its row is the one to expect. The other rows time plain INT8.
- By default Q8_0 layers run in FP16 (Path A), which is not covered here. The `fast_int8_all` preset changes that.
- The L4 times are recorded for the earlier v4 kernels, which had no outlier-safe path.
- The tables are recomputed from the times in [release_gate.py](src/gguf_gemm/release_gate.py). Those
  were transcribed and the original logs are not in this repository. For independent evidence, run the benchmark.

| GPU | Fastest case (M x N x K) | Peak throughput |
|---|---|---|
| RTX 3090 (sm_86) | Flux-ffn-up 8192x12288x3072 Q4_K | 152.8 TF |
| L4 (sm_89) | Wan2.2-attn 4096x5120x5120 Q4_K | 91.3 TF |

Test systems: RTX 3090 at 420 W with CUDA 13.0 and PyTorch 2.9.1; L4 at 72 W with CUDA 12.6 and PyTorch 2.6.

**These are not end-to-end speedups.** Attention, RoPE, LayerNorm and VAE decode run as before, so the gain in
seconds per iteration is smaller.

### VRAM

Temporary memory per layer: our scratch buffer, or the FP16 weight matrix that a dequantizing loader allocates.

| GPU | Buffer | Smallest | Largest |
|---|---|---|---|
| RTX 3090 (sm_86) | v5 scratch | 2.57 MiB | 21.04 MiB |
| RTX 3090 (sm_86) | Dequantized weight | 18 MiB | 135 MiB |
| L4 (sm_89) | v5 scratch | 6.03 MiB | 13.65 MiB |
| L4 (sm_89) | Dequantized weight | 18 MiB | 135 MiB |

## Outlier safety

A few very large activation channels ruin plain INT8 quantization. The outlier-safe path computes up to 64 such
channels separately. If there are more, it switches the layer to the exact FP16 path (Path A).

The CPU reference of the kernels passes 20/20 stress cases, with a relative L2 error of at most 1.5% and a cosine
similarity of at least 0.9999. The recorded RTX 3090 runs also passed 20/20. These are their errors on Wan 2.2 Q4_K:

| GPU | Activations | Plain INT8 | Outlier-safe |
|---|---|---|---|
| RTX 3090 (sm_86) | Gaussian | 1.25% | 1.25% |
| RTX 3090 (sm_86) | 16 channels at 15x | 5.67% | 0.96% |
| RTX 3090 (sm_86) | 32 channels at 30x | 6.42% | 0.49% |
| RTX 3090 (sm_86) | 64 skewed channels at 25x | 6.38% | 0.05% |
| RTX 3090 (sm_86) | Student-t, df=3 | 4.54% | 0.05% |

At 30x the error falls from 6.42% to 0.49% (13.16x). Student-t takes Path A.

## Install

Needs Python 3.12 or newer, and setuptools 77 or newer for the second command.

```bash
pip install .
pip install --no-build-isolation .
```

Without the CUDA library, layers keep running their original code. To install it too:

```bash
python setup.py bdist_wheel --build-mode=cuda_v5_cmake && pip install dist/*.whl
```

To build only the library, with `nvcc` on `PATH`:

```bash
cmake -S native/v5 -B build && cmake --build build
```

## ComfyUI

Copy or link [comfyui_nodes](comfyui_nodes) into `ComfyUI/custom_nodes`, or use the all-in-one ComfyUI package at
[Ixapta/ComfyUI-Ixapta](https://github.com/Ixapta/ComfyUI-Ixapta). Load a model with ComfyUI-GGUF and connect
it to **Ixapta GGUF DiT GEMM Patcher**. The optional **Outlier-Safe Config** node selects the preset.

Layers with a LoRA run their original ComfyUI-GGUF code, so they work but are not faster. The `report` output lists
the route of every layer. From Python:

```python
from comfyui_nodes.gguf_dit_gemm_nodes import IxiGGUFDiTGEMMPatcher, IxiGGUFOutlierSafeConfig


def accelerate(model):
    (config,) = IxiGGUFOutlierSafeConfig().build_config("outlier_safe_default", 3.5, 9.0, 64)
    return IxiGGUFDiTGEMMPatcher().patch_model(model, config)  # model, report
```

## PyTorch and diffusers

`patch_gguf_dit(model)` replaces the GGUF linear layers of any module tree, such as MiniMax H3, Moss Image, Flux,
Wan 2.2, SD3.5 or HunyuanVideo. The default backend is a slow NumPy reference; pass the CUDA backend for speed.
`IxiGGUFLinear` is a single layer over packed bytes.

```python
from gguf_gemm import ExecutionBackend, IxiGGUFLinear, OutlierSafeConfig, patch_gguf_dit, torch_api


def accelerate(pipe):  # unpatch_gguf_dit(handle) undoes it
    return patch_gguf_dit(pipe.transformer, backend=ExecutionBackend.CUDA_V5_NATIVE)


def q4_k_layer(packed_weight, in_features, out_features):
    engine = torch_api.open_engine(OutlierSafeConfig(), ExecutionBackend.CUDA_V5_NATIVE)
    return IxiGGUFLinear(packed_weight, 12, in_features, out_features, engine=engine)
```

## Reproduce

[repro_vs_comfyui_gguf.py](benchmarks/repro_vs_comfyui_gguf.py) prints its plan without a GPU, or runs it:

```bash
python benchmarks/repro_vs_comfyui_gguf.py --mode dry-run-plan --arch sm_86
python benchmarks/repro_vs_comfyui_gguf.py --mode local-gpu --arch sm_86 --library build/libggf_v5.so \
    --comfyui-gguf-dequant ../ComfyUI-GGUF/dequant.py
```

For an L4, use `--mode modal-l4 --arch sm_89` in a Modal container. This times both INT8 paths, dense FP16 and, if
`--comfyui-gguf-dequant` is given and `gguf` installed, ComfyUI-GGUF, but not the other two baselines.

[verify_package_regression.py](benchmarks/verify_package_regression.py) audits the package, this README and the
outlier cases:

```bash
python benchmarks/verify_package_regression.py
```

## License

[MIT](LICENSE)
