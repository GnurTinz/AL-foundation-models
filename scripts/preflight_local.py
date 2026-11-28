"""Local hardware, Conda environment, and repository preflight diagnostic."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _windows_memory_gib() -> Optional[Tuple[float, float]]:
    if platform.system() != "Windows":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
        return stat.ullTotalPhys / (2**30), stat.ullAvailPhys / (2**30)
    return None


def _get_ram_info() -> Dict[str, Any]:
    try:
        import psutil  # type: ignore[import-not-found]

        mem = psutil.virtual_memory()
        return {
            "status": "PASS",
            "source": "psutil",
            "total_gib": round(mem.total / (2**30), 3),
            "available_gib": round(mem.available / (2**30), 3),
        }
    except ImportError:
        win_mem = _windows_memory_gib()
        if win_mem is not None:
            return {
                "status": "PASS",
                "source": "Win32 GlobalMemoryStatusEx",
                "total_gib": round(win_mem[0], 3),
                "available_gib": round(win_mem[1], 3),
            }
        return {
            "status": "WARN",
            "source": "unavailable",
            "total_gib": None,
            "available_gib": None,
        }


def _check_nvidia_smi() -> Dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"status": "NOT_CHECKED", "reason": "nvidia-smi not on PATH"}
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=index,name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "driver_version": parts[2],
                        "memory_total_mib": float(parts[3]),
                        "memory_free_mib": float(parts[4]),
                    }
                )
        return {"status": "PASS", "gpus": gpus}
    except Exception as exc:
        return {"status": "WARN", "error": f"{type(exc).__name__}: {exc}"}


def _check_imports() -> Dict[str, Any]:
    required_pkgs = [
        "numpy",
        "torch",
        "torchvision",
        "pytorch_lightning",
        "torchmetrics",
        "hydra",
        "omegaconf",
        "h5py",
        "faiss",
        "scipy",
        "dotenv",
        "rich",
    ]
    optional_pkgs = [
        "open_clip",
        "sklearn",
        "pytest",
        "psutil",
        "matplotlib",
    ]

    results: Dict[str, Any] = {"required": {}, "optional": {}}
    req_ok = True
    for name in required_pkgs:
        try:
            mod = importlib.import_module(name)
            results["required"][name] = {
                "status": "PASS",
                "version": str(getattr(mod, "__version__", "unknown")),
            }
        except Exception as exc:
            req_ok = False
            results["required"][name] = {
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            }

    for name in optional_pkgs:
        try:
            mod = importlib.import_module(name)
            results["optional"][name] = {
                "status": "PASS",
                "version": str(getattr(mod, "__version__", "unknown")),
            }
        except Exception as exc:
            results["optional"][name] = {
                "status": "WARN",
                "error": f"{type(exc).__name__}: {exc}",
            }

    results["status"] = "PASS" if req_ok else "FAIL"
    return results


def _check_repo_imports() -> Dict[str, Any]:
    modules = [
        "ALFM.src.run.al_train",
        "ALFM.src.query_strategies.dropout",
        "ALFM.src.query_strategies.registry",
        "ALFM.src.classifiers.classifier_wrapper",
        "ALFM.src.clustering.kmeans",
        "ALFM.src.run.utils",
    ]
    out: Dict[str, Any] = {}
    all_ok = True
    for name in modules:
        try:
            importlib.import_module(name)
            out[name] = {"status": "PASS"}
        except Exception as exc:
            all_ok = False
            out[name] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    return {"status": "PASS" if all_ok else "FAIL", "modules": out}


def _check_torch_runtime() -> Dict[str, Any]:
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        mps_avail = bool(mps and mps.is_available())
        cuda_avail = bool(torch.cuda.is_available())
        gpus = []
        for idx in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": prop.name,
                    "free_gib": round(free_b / (2**30), 3),
                    "total_gib": round(total_b / (2**30), 3),
                }
            )
        device = "cuda" if cuda_avail else ("mps" if mps_avail else "cpu")
        z = torch.randn(8, 16, device=device)
        head = torch.nn.Linear(16, 5).to(device)
        loss = torch.nn.functional.cross_entropy(
            head(z), torch.arange(8, device=device) % 5
        )
        loss.backward()
        finite_loss = bool(torch.isfinite(loss).item())
        finite_grads = all(
            bool(torch.isfinite(p.grad).all().item())
            for p in head.parameters()
            if p.grad is not None
        )
        if not (finite_loss and finite_grads):
            return {
                "status": "FAIL",
                "device": device,
                "error": "non-finite loss or gradient",
            }
        return {
            "status": "PASS",
            "torch_version": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cuda_available": cuda_avail,
            "mps_available": mps_avail,
            "gpus": gpus,
            "test_device": device,
            "tiny_forward_backward": "PASS",
        }
    except Exception as exc:
        return {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}


def _check_clustering_runtime() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    try:
        import faiss
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.standard_normal((32, 8)).astype(np.float32)

        # CPU FAISS test
        try:
            km_cpu = faiss.Kmeans(8, 4, niter=5, gpu=False, verbose=False)
            km_cpu.train(x)
            _, idx_cpu = km_cpu.index.search(x, 1)
            result["faiss_cpu"] = {
                "status": "PASS",
                "unique_clusters": int(len(np.unique(idx_cpu))),
            }
        except Exception as exc:
            result["faiss_cpu"] = {
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            }

        # GPU FAISS test (repo kmeans.py uses gpu=1)
        try:
            km_gpu = faiss.Kmeans(8, 4, niter=5, gpu=1, verbose=False)
            km_gpu.train(x)
            _, idx_gpu = km_gpu.index.search(x, 1)
            result["faiss_gpu"] = {
                "status": "PASS",
                "unique_clusters": int(len(np.unique(idx_gpu))),
            }
        except Exception as exc:
            result["faiss_gpu"] = {
                "status": "WARN",
                "error": f"{type(exc).__name__}: {exc}",
            }

        if result["faiss_gpu"]["status"] == "PASS":
            result["status"] = "PASS"
            result["recommended_backend"] = "faiss_gpu"
        elif result["faiss_cpu"]["status"] == "PASS":
            result["status"] = "WARN"
            result["recommended_backend"] = "faiss_cpu"
        else:
            result["status"] = "FAIL"
            result["recommended_backend"] = None
    except Exception as exc:
        result = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    return result


def _disk_free_gib(path: Path) -> Optional[float]:
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    if not target.exists():
        return None
    return round(shutil.disk_usage(target).free / (2**30), 3)


def _check_paths_and_caches() -> Dict[str, Any]:
    from dotenv import dotenv_values

    env_candidates = [REPO_ROOT / "ALFM" / ".env", REPO_ROOT / ".env"]
    env_file = next((p for p in env_candidates if p.exists()), None)
    env_vals = dotenv_values(env_file) if env_file else {}

    paths_info: Dict[str, Any] = {
        "repo_root": {
            "path": str(REPO_ROOT),
            "exists": REPO_ROOT.exists(),
            "disk_free_gib": _disk_free_gib(REPO_ROOT),
        }
    }
    feature_files: List[str] = []
    for key in ("DATASET_DIR", "MODEL_CACHE_DIR", "FEATURE_CACHE_DIR", "LOG_DIR"):
        raw = env_vals.get(key)
        if raw:
            p = Path(raw)
            exists = p.exists()
            info: Dict[str, Any] = {
                "path": str(p),
                "exists": exists,
                "disk_free_gib": _disk_free_gib(p),
            }
            if key == "FEATURE_CACHE_DIR" and exists:
                hdf_files = [str(f) for f in p.rglob("*.hdf")]
                feature_files.extend(hdf_files)
                info["hdf_files_found"] = len(hdf_files)
                info["sample_hdf_files"] = hdf_files[:10]
            paths_info[key] = info
        else:
            paths_info[key] = {"path": None, "exists": False, "disk_free_gib": None}

    # Also scan repo for any local .hdf feature caches
    repo_hdfs = [str(f) for f in REPO_ROOT.rglob("*.hdf")]
    for f in repo_hdfs:
        if f not in feature_files:
            feature_files.append(f)

    status = "PASS" if (env_file is not None and len(feature_files) > 0) else "WARN"
    return {
        "status": status,
        "env_file": str(env_file) if env_file else None,
        "paths": paths_info,
        "feature_hdf_files_found": feature_files,
    }


def _memory_estimates() -> Dict[str, Any]:
    # Reference CIFAR-100 with DINOv2 ViT-g/14 (N=50000, N_test=10000, d=1536, C=100)
    n_train, n_test, d, c = 50000, 10000, 1536, 100
    v_emb_bytes = 4 * (n_train + n_test) * d
    v_prob_bytes = 4 * n_train * c
    return {
        "reference_cifar100_dinov2_vitg14": {
            "N_train": n_train,
            "N_test": n_test,
            "embedding_dim": d,
            "num_classes": c,
            "V_emb_bytes": v_emb_bytes,
            "V_emb_gib": round(v_emb_bytes / (2**30), 4),
            "V_prob_bytes": v_prob_bytes,
            "V_prob_gib": round(v_prob_bytes / (2**30), 4),
        }
    }


def run_preflight(output_path: Optional[Path] = None) -> Dict[str, Any]:
    ram = _get_ram_info()
    nvidia = _check_nvidia_smi()
    pkgs = _check_imports()
    repo_imports = _check_repo_imports()
    torch_rt = _check_torch_runtime()
    clustering = _check_clustering_runtime()
    caches = _check_paths_and_caches()
    mem_est = _memory_estimates()

    blockers: List[str] = []
    if pkgs["status"] == "FAIL":
        blockers.append("Missing required Python dependencies in alfm_env.")
    if repo_imports["status"] == "FAIL":
        blockers.append("Failed to import core ALFM repository modules.")
    if torch_rt["status"] == "FAIL":
        blockers.append("PyTorch forward/backward sanity test failed.")
    if clustering["status"] == "FAIL":
        blockers.append("FAISS clustering runtime failed on both CPU and GPU.")

    local_data_ready = len(caches["feature_hdf_files_found"]) > 0
    if not local_data_ready:
        blockers.append(
            "No local pre-extracted feature cache (.hdf) or configured ALFM/.env found; "
            "real-dataset local_smoke and full_experiment require local feature caches."
        )

    synthetic_ready = (
        pkgs["status"] == "PASS"
        and repo_imports["status"] == "PASS"
        and torch_rt["status"] == "PASS"
        and clustering["status"] != "FAIL"
    )

    if synthetic_ready and local_data_ready:
        selected_profile = "local_smoke"
    elif synthetic_ready:
        selected_profile = "synthetic_smoke"
    else:
        selected_profile = "blocked"

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "system": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "ram": ram,
            "nvidia_smi": nvidia,
        },
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "prefix": sys.prefix,
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        },
        "dependencies": pkgs,
        "repo_imports": repo_imports,
        "torch_runtime": torch_rt,
        "clustering_runtime": clustering,
        "paths_and_caches": caches,
        "memory_estimates": mem_est,
        "profiles": {
            "synthetic_smoke": "PASS" if synthetic_ready else "FAIL",
            "local_smoke": "PASS" if (synthetic_ready and local_data_ready) else "WARN",
            "full_experiment": "NOT_CHECKED",
        },
        "selected_profile": selected_profile,
        "blockers": blockers,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ALFM local preflight checks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "ALFM" / "logs" / "preflight.json",
        help="Path to write preflight.json",
    )
    args = parser.parse_args()
    report = run_preflight(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

