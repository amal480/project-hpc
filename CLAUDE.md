# tta project: DGX setup

The server rules in `~/.claude/CLAUDE.md` apply here too: this is a shared DGX, so only work inside my folder,
pick a free GPU, and don't touch other users' containers.

## Fixed environment (use only this one, so every result in the paper comes from the same setup)

Image: **`nvcr.io/nvidia/pytorch:25.04-py3`**

Checked on 2026-11-26 (on GPU 4):

| | DGX (25.04 image) | Laptop (original results) |
|---|---|---|
| Python | 3.12.3 | 3.10 |
| PyTorch | 2.7.0a0 (NVIDIA build nv25.04) | 2.7.1 |
| CUDA | 12.9 (Forward Compatibility mode, host driver 535 / CUDA 12.2) | 11.8 |
| torchvision | 0.22.0a0 | 0.22.1 |
| numpy | 1.26.4 | 2.2.6 |
| OpenCV | 4.10.0 | 5.0.0 |
| scikit-learn | 1.6.1 | 1.7.2 |

`torch.cuda.is_available()` is True and a GPU matmul works. numpy, OpenCV and scikit-learn are
older in the image than on the laptop. Do not upgrade them inside the image unless a result
actually depends on it, and if you do, write the change down here.

## How to run

1. Pick a free GPU: `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`
2. Run with that GPU number as `N`:

```bash
docker run --rm --name tve25csai03_<job> \
  --user $(id -u):$(id -g) -e HOME=/workspace \
  --gpus '"device=N"' --shm-size=16g \
  -v /raid/Colleges/cet/CS/mtech/tve25csai03:/workspace -w /workspace/tta \
  nvcr.io/nvidia/pytorch:25.04-py3 \
  /workspace/tta/.venv/bin/python <script>.py
```

- `--user ... -e HOME=/workspace` makes files belong to `tve25csai03` instead of root. It is required.
- Always prefix container names with `tve25csai03_` so it's clear they are mine.
- `--rm` removes the container when the job ends. For long jobs, add `-d` and check them with
  `docker logs -f tve25csai03_<job>`.
- Folders: `tta/baseline`, `tta/data`, `tta/out` (write outputs here).

## Environment tracking (rules)

- **Always run scripts with `/workspace/tta/.venv/bin/python`**, never plain `python`.
- **Add every new package to `requirements.txt` with an exact version** (`pkg==x.y.z`), and install it
  only into the venv: `/workspace/tta/.venv/bin/pip install pkg==x.y.z`. Never use `pip install --user`.
- After any package change, refresh the snapshot (inside a container):
  `/workspace/tta/.venv/bin/pip freeze > /workspace/tta/env/pip-freeze.txt`
- Every experiment saves its environment at the top of its results JSON:
  ```python
  import torch, numpy, cv2, sys
  env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
         "numpy": numpy.__version__, "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0)}
  ```

| File | What it is |
|---|---|
| `.venv/` | venv made with `--system-site-packages` inside the 25.04 image: uses the image's torch/numpy/cv2, holds only extras. Only works inside the container. Don't edit by hand. |
| `requirements.txt` | Packages added on top of the image, pinned. |
| `env/image.txt` | Exact image digest (`sha256:d1eac622…`). Refresh on the host with `docker inspect --format '{{index .RepoDigests 0}}' nvcr.io/nvidia/pytorch:25.04-py3` (`docker image inspect` is blocked by settings.json). |
| `env/pip-freeze.txt` | Full snapshot of everything installed. |
