import csv
import gc
import os
import random
import tempfile
from typing import Any, Iterable, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_gpu_full() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()


def is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or ("cublas" in msg and "alloc" in msg)
    )


def append_row_csv(path: str, row: dict, fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fieldnames})


def safe_cfg_name(s: Any) -> str:
    return str(s).replace("/", "_").replace(" ", "").replace(":", "_")


def atomic_torch_save(obj: Any, path: str, *, retries: int = 3) -> None:
    """Best-effort atomic save to avoid half-written checkpoints."""
    abs_path = os.path.abspath(path)
    directory = os.path.dirname(abs_path) or "."
    os.makedirs(directory, exist_ok=True)

    last_err: Optional[BaseException] = None
    for _ in range(max(1, int(retries))):
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=".tmp_ckpt_", suffix=".pt", dir=directory)
            os.close(fd)
            torch.save(obj, tmp_path)
            os.replace(tmp_path, abs_path)
            return
        except BaseException as e:
            last_err = e
            try:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    if last_err is not None:
        torch.save(obj, abs_path)


def count_parameters(params: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in params if p.requires_grad))
