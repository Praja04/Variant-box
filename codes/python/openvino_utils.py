# -*- coding: utf-8 -*-
"""
Shared OpenVINO & Intel iGPU/CPU runtime helper untuk model YOLO.
Digunakan bersama oleh pallet_eval_autocapture.py dan mid_reader.py.
"""

import os
import time
import numpy as np


def has_openvino() -> bool:
    """Cek apakah paket openvino terpasang di environment Python aktif."""
    try:
        import openvino  # noqa: F401
        return True
    except Exception:
        return False


def detect_intel_gpu_device():
    """
    Deteksi Intel iGPU (mis. Intel UHD Graphics 730) lewat OpenVINO.
    Mengembalikan tuple (ultralytics_device, full_device_name), atau (None, None) jika tidak ada.
    """
    try:
        import openvino as ov
        core = ov.Core()
        devices = list(core.available_devices)
    except Exception:
        return None, None

    fallback = None
    for dev in devices:
        if dev == "GPU" or dev.startswith("GPU."):
            try:
                name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                name = dev
            low = name.lower()
            if any(tok in low for tok in ("intel", "uhd", "iris", "arc", "hd graphics")):
                return f"intel:{dev.lower()}", name
            if fallback is None and not any(tok in low for tok in ("nvidia", "amd", "radeon")):
                fallback = (f"intel:{dev.lower()}", name)
    return fallback if fallback is not None else (None, None)


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cuda_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "CUDA GPU"


def _ensure_openvino_model(pt_path: str, imgsz: int = 640, want_fp16: bool = True):
    """
    Cari atau export model *_openvino_model di samping file .pt.
    Menyimpan marker '.precision' agar FP16 (GPU) vs FP32 (CPU) sesuai target device.
    """
    from ultralytics import YOLO

    base, ext = os.path.splitext(pt_path)
    if os.path.isdir(pt_path) or ext.lower() == ".xml":
        return pt_path

    ov_dir = f"{base}_openvino_model"
    stem = os.path.basename(base)
    ov_xml = os.path.join(ov_dir, f"{stem}.xml")
    prec_file = os.path.join(ov_dir, ".precision")
    want_prec = "fp16" if want_fp16 else "fp32"

    need_export = not os.path.exists(ov_xml)
    if not need_export and os.path.exists(pt_path):
        try:
            if os.path.getmtime(pt_path) > os.path.getmtime(ov_xml) + 1.0:
                need_export = True
        except OSError:
            pass
    if not need_export:
        cur_prec = None
        if os.path.exists(prec_file):
            try:
                with open(prec_file, "r", encoding="utf-8") as f:
                    cur_prec = f.read().strip().lower()
            except OSError:
                cur_prec = None
        if cur_prec != want_prec:
            need_export = True

    if need_export:
        print(f"  [OpenVINO] Mengexport {os.path.basename(pt_path)} -> {want_prec.upper()} IR (sekali di awal)...")
        t0 = time.time()
        model = YOLO(pt_path)
        export_kwargs = {"format": "openvino", "imgsz": imgsz}
        if want_fp16:
            export_kwargs["quantize"] = 16
        try:
            exported = model.export(**export_kwargs)
        except TypeError:
            export_kwargs.pop("quantize", None)
            export_kwargs["half"] = want_fp16
            exported = model.export(**export_kwargs)
        ov_dir = os.path.normpath(str(exported))
        try:
            with open(os.path.join(ov_dir, ".precision"), "w", encoding="utf-8") as f:
                f.write(want_prec)
        except OSError:
            pass
        print(f"  [OpenVINO] Export selesai ({time.time() - t0:.1f}s): {ov_dir}")

    return os.path.normpath(ov_dir)


def resolve_yolo_runtime(
    model_path: str,
    backend: str = "auto",
    device: str = "auto",
    imgsz: int = 640,
    auto_export: bool = True,
):
    """
    Pilih model path, backend, dan device terbaik untuk Ultralytics YOLO:
      - CUDA GPU tersedia + backend/device auto -> .pt dengan CUDA FP16.
      - Tidak ada CUDA + OpenVINO Intel GPU tersedia -> *_openvino_model FP16 di intel:gpu.X.
      - Explicit --backend openvino / --device intel:cpu -> *_openvino_model FP32 di CPU.
      - Fallback aman -> .pt di CPU jika OpenVINO tidak terpasang atau export gagal.
    """
    backend = (backend or "auto").lower()
    device_raw = (device or "auto").strip()
    device_low = device_raw.lower()

    is_ov_dir = os.path.isdir(model_path) or model_path.lower().endswith(".xml")

    if not is_ov_dir and backend in ("auto", "pt") and device_low in ("auto", "cuda") and _has_cuda():
        return {
            "model_path": model_path,
            "backend": "cuda",
            "device": None,
            "use_half": True,
            "desc": f"{_cuda_name()} (CUDA FP16 ON)",
        }

    if backend == "pt" or device_low == "cpu":
        if not is_ov_dir:
            return {
                "model_path": model_path,
                "backend": "pt",
                "device": "cpu" if device_low == "cpu" else None,
                "use_half": False,
                "desc": "CPU mode (PyTorch FP32)",
            }

    if backend in ("auto", "openvino") or device_low.startswith("intel:") or is_ov_dir:
        if has_openvino():
            ov_device = None
            ov_name = None
            if device_low.startswith("intel:"):
                ov_device = device_low
                ov_name = device_raw.upper()
            elif device_low == "auto":
                igpu_dev, igpu_name = detect_intel_gpu_device()
                if igpu_dev is not None:
                    ov_device, ov_name = igpu_dev, igpu_name
                elif backend == "openvino" or is_ov_dir:
                    ov_device, ov_name = "intel:cpu", "Intel CPU"

            if ov_device is not None:
                is_gpu = "gpu" in ov_device
                want_fp16 = is_gpu
                try:
                    ov_path = model_path if is_ov_dir else (
                        _ensure_openvino_model(model_path, imgsz=imgsz, want_fp16=want_fp16)
                        if auto_export else model_path
                    )
                    if os.path.exists(ov_path):
                        prec_lbl = "FP16" if want_fp16 else "FP32"
                        return {
                            "model_path": ov_path,
                            "backend": "openvino",
                            "device": ov_device,
                            "use_half": False,
                            "desc": f"OpenVINO {ov_name} ({ov_device}, {prec_lbl})",
                        }
                except Exception as e:
                    print(f"  [OpenVINO WARN] Gagal siapkan OpenVINO ({e}), fallback ke PyTorch CPU.")
        elif backend == "openvino":
            print("  [OpenVINO WARN] Paket 'openvino' belum terpasang (jalankan: pip install openvino). Fallback ke PyTorch CPU.")

    return {
        "model_path": model_path,
        "backend": "pt",
        "device": None,
        "use_half": False,
        "desc": "CPU mode (PyTorch FP32)",
    }


def warmup_yolo_model(model, imgsz: int = 640, device=None, use_half: bool = False):
    """Jalankan 1 frame dummy saat startup agar kompilasi kernel awal (OpenVINO/CUDA) selesai sebelum box lewat."""
    if model is None:
        return
    try:
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        kwargs = {"conf": 0.5, "verbose": False, "imgsz": imgsz}
        if device is not None:
            kwargs["device"] = device
        if use_half:
            kwargs["half"] = True
        model(dummy, **kwargs)
    except Exception:
        pass
