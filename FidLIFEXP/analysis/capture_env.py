"""
Capture all hardware / software environment info for benchmarking records.
Saves a JSON + human-readable text file alongside experiment outputs.
"""

import os, sys, json, platform, subprocess, datetime, importlib
from pathlib import Path

try:
    import torch
    import torch.utils.cpp_extension
except ImportError:
    torch = None

try:
    import triton
except ImportError:
    triton = None

try:
    import numpy as np
except ImportError:
    np = None


# ── helpers ──

def _run(cmd: list[str], timeout=10) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def _nvidia_smi_query(keys: list[str]) -> list[dict]:
    """Query nvidia-smi for each GPU."""
    query = ",".join(keys)
    out = _run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    if not out:
        return []
    rows = []
    for line in out.strip().split("\n"):
        vals = [v.strip() for v in line.split(",")]
        rows.append(dict(zip(keys, vals)))
    return rows


def _nvidia_smi_topology() -> str:
    return _run(["nvidia-smi", "topo", "-m"])


def _numactl_hw() -> str:
    return _run(["numactl", "--hardware"])


def _lscpu() -> str:
    return _run(["lscpu"])


def _lspci_gpu() -> str:
    return _run(["lspci", "-vnn"])


def _cpu_info() -> dict:
    info = {"model": "", "cores_physical": 0, "cores_logical": 0, "arch": ""}
    lscpu = _lscpu()
    for line in lscpu.split("\n"):
        line = line.strip()
        if "Model name" in line:
            info["model"] = line.split(":")[-1].strip()
        elif "CPU(s)" in line and not "NUMA" in line and not "Core" in line and not "Thread" in line:
            try:
                info["cores_logical"] = int(line.split(":")[-1].strip())
            except ValueError:
                pass
        elif "Core(s) per socket" in line:
            try:
                info["cores_physical"] = int(line.split(":")[-1].strip())
            except ValueError:
                pass
        elif "Architecture" in line:
            info["arch"] = line.split(":")[-1].strip()
    return info


def _gpu_info() -> list[dict]:
    """Detailed per-GPU info via torch + nvidia-smi."""
    gpus = []
    keys = ["index", "name", "compute_cap", "memory.total", "memory.free",
            "clocks.current.graphics", "clocks.current.memory",
            "power.draw", "temperature.gpu"]
    rows = _nvidia_smi_query(keys)
    for i, row in enumerate(rows):
        entry = {
            "index": int(row.get("index", i)),
            "name": row.get("name", ""),
            "compute_capability": row.get("compute_cap", ""),
            "memory_total_mib": row.get("memory.total", ""),
            "memory_free_mib": row.get("memory.free", ""),
            "clock_graphics_mhz": row.get("clocks.current.graphics", ""),
            "clock_memory_mhz": row.get("clocks.current.memory", ""),
            "power_draw_w": row.get("power.draw", ""),
            "temperature_c": row.get("temperature.gpu", ""),
        }
        # enrich with PyTorch
        if torch is not None and torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(i)
                entry["torch_device_name"] = props.name
                entry["total_memory_b"] = props.total_memory
                entry["compute_capability"] = f"{props.major}.{props.minor}"
                entry["multi_processor_count"] = props.multi_processor_count
                entry["max_threads_per_multi_processor"] = props.max_threads_per_multi_processor
                entry["clock_rate_khz"] = props.clock_rate
                entry["mem_clock_rate_khz"] = props.memory_clock_rate
            except Exception:
                pass
        gpus.append(entry)
    return gpus


def _cuda_info() -> dict:
    info = {}
    info["nvidia_driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"])
    if torch is not None:
        info["torch_cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_version"] = torch.version.cuda or ""
        info["torch_cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else ""
        info["torch_cuda_gb_count"] = torch.cuda.device_count()
        try:
            info["cuda_home"] = os.environ.get("CUDA_HOME", "") or os.environ.get("CUDA_PATH", "")
        except Exception:
            pass
        # NCCL
        try:
            from torch.distributed import nccl
            info["nccl_version"] = nccl.version() if hasattr(nccl, "version") else ""
        except Exception:
            pass
        # cuDNN frontend
        try:
            info["cudnn_frontend"] = importlib.util.find_spec("cudnn") is not None
        except Exception:
            pass
    # nvcc
    nvcc_out = _run(["nvcc", "--version"])
    info["nvcc_version"] = nvcc_out
    return info


def _triton_info() -> dict:
    info = {"available": triton is not None}
    if triton is not None:
        try:
            info["version"] = triton.__version__
        except AttributeError:
            info["version"] = ""
        # Triton INTERPRETER / compiled cache etc.
        try:
            info["compiled_target"] = triton.runtime.driver.active.get_current_target() if hasattr(triton.runtime, "driver") else ""
        except Exception:
            pass
    return info


def _try_attr(obj, name, default=""):
    """Safe getattr that works around modules with custom __getattr__ raising AssertionError."""
    try:
        return getattr(obj, name, default)
    except AssertionError:
        return default


def _pytorch_info() -> dict:
    if torch is None:
        return {}
    info = {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda or "",
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "",
        "cudnn_enabled": torch.backends.cudnn.enabled if hasattr(torch.backends.cudnn, "enabled") else "",
        "mkldnn_available": _try_attr(torch.backends.mkldnn, "is_available", lambda: False)(),
        "openmp_available": _try_attr(torch.backends.openmp, "is_available", lambda: False)(),
        "mps_available": _try_attr(torch.backends.mps, "is_available", lambda: False)(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32 if hasattr(torch.backends.cuda.matmul, "allow_tf32") else "",
        "allow_bf16_red": _try_attr(torch.backends.cuda.matmul, "allow_bf16_reduction", ""),
    }
    # CXX11 ABI
    try:
        info["cxx11_abi"] = torch._C._GLIBCXX_USE_CXX11_ABI
    except Exception:
        pass
    # CUDA architectures compiled
    try:
        info["cuda_arch_list"] = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    except Exception:
        pass
    return info


def _system_info() -> dict:
    mem = _run(["free", "-h"])
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_compiler": platform.python_compiler(),
        "memory": mem.split("\n")[0:3] if mem else [],
        "numactl": _numactl_hw(),
        "cpu": _cpu_info(),
        "lscpu_raw": _lscpu(),
    }


def _pip_freeze() -> str:
    return _run([sys.executable, "-m", "pip", "freeze"], timeout=30)


def _conda_info() -> str:
    return _run(["conda", "info", "--envs"], timeout=10)


def _key_packages() -> dict:
    """Version of packages relevant to this project."""
    pkgs = ["torch", "triton", "numpy", "scipy", "matplotlib", "spikingjelly",
            "einops", "ninja", "pandas", "numba", "cupy", "cuda-python"]
    out = {}
    for name in pkgs:
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "installed")
        except ImportError:
            out[name] = None
        except Exception:
            out[name] = "error"
    return out


# ── main ──

def capture_env(save_dir: str = ".", tag: str = "") -> dict:
    """Gather everything and write JSON + text files."""
    info = {
        "timestamp": datetime.datetime.now().isoformat(),
        "system": _system_info(),
        "cpu": _cpu_info(),
        "gpus": _gpu_info(),
        "cuda": _cuda_info(),
        "triton": _triton_info(),
        "pytorch": _pytorch_info(),
        "key_packages": _key_packages(),
    }

    # raw logs
    info["raw"] = {
        "nvidia_smi_topology": _nvidia_smi_topology(),
        "lspci_gpu": _lspci_gpu(),
        "pip_freeze": _pip_freeze(),
        "conda_info": _conda_info(),
    }

    os.makedirs(save_dir, exist_ok=True)
    suffix = f"_{tag}" if tag else ""

    # JSON (canonical)
    json_path = os.path.join(save_dir, f"env{suffix}.json")
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"Environment JSON → {json_path}")

    # Human-readable summary
    txt_path = os.path.join(save_dir, f"env{suffix}.txt")
    with open(txt_path, "w") as f:
        f.write(_format_human(info))
    print(f"Environment TXT  → {txt_path}")

    return info


def _format_human(info: dict) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("ENVIRONMENT CAPTURE")
    lines.append(f"Timestamp: {info['timestamp']}")
    lines.append("=" * 72)

    # System
    sys_i = info["system"]
    lines.append("\n── System ──")
    lines.append(f"  Hostname:       {sys_i['hostname']}")
    lines.append(f"  System:         {sys_i['system']} {sys_i['release']}")
    lines.append(f"  Platform:       {sys_i['platform']}")
    lines.append(f"  Python:         {sys_i['python_version']} ({sys_i['python_compiler']})")

    # CPU
    cpu = info["cpu"]
    lines.append("\n── CPU ──")
    lines.append(f"  Model:          {cpu['model']}")
    lines.append(f"  Architecture:   {cpu['arch']}")
    lines.append(f"  Physical cores: {cpu['cores_physical']}")
    lines.append(f"  Logical cores:  {cpu['cores_logical']}")

    # GPU
    lines.append("\n── GPU(s) ──")
    gpus = info.get("gpus", [])
    if not gpus:
        lines.append("  (none detected)")
    for g in gpus:
        lines.append(f"  [{g['index']}] {g.get('torch_device_name', g['name'])}")
        lines.append(f"       Compute Capability: {g.get('compute_capability', '?')}")
        lines.append(f"       Memory:             {g.get('memory_total_mib', '?')} MiB")
        lines.append(f"       SMs:                {g.get('multi_processor_count', '?')}")
        lines.append(f"       Clock:              {g.get('clock_rate_khz', '?')} kHz")
        lines.append(f"       Mem Clock:          {g.get('mem_clock_rate_khz', '?')} kHz")
        lines.append(f"       Temp:               {g.get('temperature_c', '?')} °C")

    # CUDA
    cu = info["cuda"]
    lines.append("\n── CUDA / cuDNN ──")
    lines.append(f"  Driver:         {cu.get('nvidia_driver', '?')}")
    lines.append(f"  CUDA (torch):   {cu.get('torch_cuda_version', '?')}")
    lines.append(f"  cuDNN (torch):  {cu.get('torch_cudnn_version', '?')}")
    lines.append(f"  CUDA_HOME:      {cu.get('cuda_home', '?')}")
    lines.append(f"  nvcc:           {cu.get('nvcc_version', '?').split(chr(10))[0] if cu.get('nvcc_version') else '?'}")

    # PyTorch
    pt = info["pytorch"]
    lines.append("\n── PyTorch ──")
    for k, v in pt.items():
        lines.append(f"  {k}: {v}")

    # Triton
    tr = info["triton"]
    lines.append("\n── Triton ──")
    for k, v in tr.items():
        lines.append(f"  {k}: {v}")

    # Key packages
    lines.append("\n── Key Packages ──")
    for name, ver in info.get("key_packages", {}).items():
        lines.append(f"  {name}: {ver}")

    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


# ── CLI ──

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Capture environment info for benchmarking")
    parser.add_argument("--save_dir", type=str, default=".")
    parser.add_argument("--tag", type=str, default="", help="optional tag for filenames")
    args = parser.parse_args()
    capture_env(save_dir=args.save_dir, tag=args.tag)
    print("Done.")
