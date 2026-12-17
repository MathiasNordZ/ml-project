# Environment evidence

This is an observation of the existing environment on 2026-12-13, not a new
installation specification. No package was installed, upgraded, removed or locked.
The same observations are available in [environment.tsv](environment.tsv) for
the submission script's version check; this is not an installation lockfile.

| Item | Observed value |
| --- | --- |
| Interpreter | `/home/mathias/ml-project/.venv/bin/python` |
| Python | `3.12.16 (main, Dec  1 2026, 15:53:36) [Clang 23.1.3 ]` |
| Host | `Linux-6.18.33.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| PyTorch runtime | `2.15.0+cu132` |
| PyTorch CUDA build | `13.2` |
| cuDNN reported by PyTorch | `92600` |
| Recorded GPU in evaluation configurations | NVIDIA GeForce RTX 4070, `cuda:0` |

The saved sensitivity/architecture configurations and C-level configs record
PyTorch `2.15.0+cu132` and the RTX 4070. C-level configs also record cuDNN 92600,
`cudnn_benchmark=false` and `deterministic_algorithms=false`. Gradient archive
backend records are more specific than the top-level config: legacy and locally
deterministic cuDNN batches coexist. See `backend_batches.csv` and the plot audit.
No change to backend flags was made during cleanup.

`requirements.txt`, `pyproject.toml` and `uv.lock` remain byte-identical. They are
not equivalent environment specifications: the first has broad/unpinned bounds;
`pyproject.toml` omits Pandas, scikit-learn and Seaborn, and these packages are not
in `uv.lock`. `portfolio/c_level/requirements.txt`, referenced by its README,
is absent. Do not treat a fresh `uv sync` or `pip install -r requirements.txt`
as a verified recreation of this environment. In particular, syncing may remove
packages needed by reports. Existing manifests were left intact as requested.

The installed distribution versions below were read using
`importlib.metadata.distributions()` in `.venv`; CUDA build suffixes may appear
only in runtime module versions. They are an environment inventory, not proof
of all versions used by earlier runs. The GPU driver version, CUDA driver/runtime
compatibility, original install commands and wheel provenance were not recorded.
`nvidia-smi` is unavailable on this host's PATH; no driver version is inferred.

| Installed distribution | Version |
| --- | --- |
| Jinja2 | `3.1.6` |
| MarkupSafe | `3.0.4` |
| cloudpickle | `3.1.3` |
| contourpy | `1.4.0` |
| cuda-bindings | `13.5.1` |
| cuda-pathfinder | `1.9.1` |
| cuda-toolkit | `13.2.2` |
| cycler | `0.12.1` |
| filelock | `4.4.1` |
| fonttools | `4.69.1` |
| fsspec | `2026.9.0` |
| joblib | `1.6.0` |
| kiwisolver | `1.5.1` |
| matplotlib | `3.11.2` |
| mpmath | `1.3.0` |
| narwhals | `2.31.0` |
| networkx | `3.7` |
| numpy | `2.5.5` |
| nvidia-cublas | `13.4.1.3` |
| nvidia-cuda-cccl | `13.3.5.0.6` |
| nvidia-cuda-cupti | `13.2.86` |
| nvidia-cuda-nvrtc | `13.2.86` |
| nvidia-cuda-runtime | `13.2.86` |
| nvidia-cudnn-cu13 | `9.26.0.51` |
| nvidia-cufft | `12.2.0.57` |
| nvidia-cufile | `1.17.1.22` |
| nvidia-cusolver | `12.2.0.11` |
| nvidia-cusparse | `12.7.10.12` |
| nvidia-cusparselt-cu13 | `0.8.1` |
| nvidia-nccl-cu13 | `2.30.7` |
| nvidia-nvjitlink | `13.5.79` |
| nvidia-nvshmem-cu13 | `3.7.2` |
| nvidia-nvtx | `13.2.86` |
| packaging | `26.4` |
| pandas | `3.1.2` |
| pillow | `13.0.0` |
| pyparsing | `3.3.3` |
| python-dateutil | `4.0.0` |
| scikit-learn | `1.10.0` |
| scipy | `1.18.1` |
| seaborn | `0.13.2` |
| setuptools | `84.2.1` |
| sympy | `1.14.0` |
| threadpoolctl | `3.8.0` |
| torch | `2.15.0` |
| torchvision | `0.29.2` |
| tqdm | `4.70.1` |
| triton | `3.9.0` |
| typing_extensions | `4.16.0` |
| tzdata | `2026.6` |

To inspect without changing the environment:

```bash
.venv/bin/python --version
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())'
.venv/bin/python -c 'from importlib.metadata import distributions; print("\n".join(sorted(d.metadata["Name"] + "==" + d.version for d in distributions())))'
```
