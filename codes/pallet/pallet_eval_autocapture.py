# -*- coding: utf-8 -*-
"""
Pallet Variant Auto-Capture & Counter (Headless / GUI Mode)
Untuk deploy produksi & evaluasi pembacaan YOLO26 + MID (Barcode + PaddleOCR) di conveyor.

Fitur utama:
  1. Default Headless (tanpa GUI window) agar aman jalan lama; tambah --gui untuk pantau/atur ROI.
  2. 2 Mode ROI & Capture Line (tersimpan di roi_config.json):
       - RECT   : Detect ROI persegi + 1 garis capture vertikal otomatis.
       - CUSTOM : Detect ROI polygon bebas/abstrak + 1 garis capture lurus miring/serong + flip arah.
  3. Per-box tracking di Capture Line + anti-skip saat stream lag (LAG_FLUSH) + sliding-window 4 frame.
  4. Filter anti background noise (confidence, geometri box, containment/bridge overlap, objek diam).
  5. Auto-save raw/overlay (detected_raw & detected_overlay) + MID (Barcode & PaddleOCR) & Excel (.xlsx).

Contoh jalankan:
  python pallet_eval_autocapture.py            # Headless (pakai roi_config.json)
  python pallet_eval_autocapture.py --gui      # Dengan GUI window (untuk cek/atur ROI)
"""

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import openpyxl

# Setup path ke modul python (untuk mid_reader)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "python"))
if PYTHON_DIR not in sys.path:
    sys.path.append(PYTHON_DIR)

from openvino_utils import resolve_yolo_runtime, warmup_yolo_model

# ============= CONFIGURATION =============
VARIANT_CONFIG = {
    0: {"name": "Sachet_20gr_LunchBox",    "color": (0, 200, 80)},
    1: {"name": "Variant_YB77",            "color": (0, 165, 255)},
    2: {"name": "Variant_BB725",           "color": (80, 80, 255)},
    3: {"name": "Variant_YB_P_700_G",      "color": (0, 220, 0)},
    4: {"name": "Variant_BB_P_270G_H",     "color": (255, 120, 0)},
    5: {"name": "Variant_YB_P_700G_NONPROMO", "color": (0, 0, 255)},
    6: {"name": "Variant_YB_P_550G_H",     "color": (180, 50, 0)},
    7: {"name": "Variant_YB_P_250_G",      "color": (0, 140, 255)},
    8: {"name": "Variant_BB_P_77G_H_N",    "color": (200, 50, 180)},
    9: {"name": "Variant_YB_P_1000G",      "color": (180, 105, 255)},
}

CAMERA_SOURCE         = "rtsp://admin:1q2w3e4r@10.11.9.128:554/Streaming/Channels/101"
CONFIDENCE_THRESHOLD  = 0.50    # Dinaikkan dari 0.40 untuk menekan background noise
TRIGGER_FRAMES        = 3       # 3 frame nyata kamera (di 15 FPS = ~0.2 detik setelah lewat Capture Line)
CAPTURE_LINE_RATIO    = 0.60    # Posisi 1 garis capture vertikal di dalam ROI (0.50 = tengah ROI)
EMPTY_RESET_FRAMES    = 2       # Jumlah frame kosong berturut-turut untuk reset state ROI
MAX_FRAME_STEP_PX     = 320.0   # Toleransi gerak maju 1 box antar-frame (tahan loncatan saat stream lag)
TRACK_EXPIRE_FRAMES   = 6       # ~0.4 detik untuk track belum capture
CAPTURED_EXPIRE_FRAMES = 15     # ~1.0 detik untuk track sudah capture agar roller/flicker tidak double-count
MAX_BACKWARD_PX       = 25.0    # Batas mundur maksimal saat masih terlihat agar track tidak pindah ke box belakang
MIN_TRACK_MOVE_PX     = 15.0    # Minimal perpindahan px agar objek diam (background noise) tidak dihitung
LAG_FLUSH_MIN_CONF    = 0.65    # Confidence minimal untuk flush box 1-frame yang keburu hilang saat stream lag

# Filter Geometri Box (ternormalisasi terhadap ukuran frame, anti background noise & box overlap raksasa)
MIN_BOX_W_NORM        = 0.06
MIN_BOX_H_NORM        = 0.07
MAX_BOX_AREA_NORM     = 0.45
MIN_BOX_ASPECT        = 0.45
MAX_BOX_ASPECT        = 2.60
ENABLE_FP16          = True
AUTO_MID_READ        = True
CLASS_VOTE_WINDOW    = 4       # Sliding window 4 frame terakhir per track (tahan blur/kedip tanpa bawa frame jauh)
MID_RETRY_FRAMES     = 2       # 1 frame utama + 1 frame cadangan (ringan, anti-lag)
EXCEL_FLUSH_EVERY    = 20      # Simpan .xlsx tiap 20 capture (plus saat idle/keluar) agar tidak berat tiap box

# Mode CUSTOM: redupkan & blur area di luar polygon pada gambar yang masuk ke YOLO
DIM_OUTSIDE_POLY_FACTOR = 0.25  # 0.25 = redup 25% di luar polygon (1.0 = tidak diredupkan)
BLUR_OUTSIDE_POLY       = True

ROI_CONFIG_FILE = os.path.join(SCRIPT_DIR, "roi_config.json")
RUN_DATE_STR    = datetime.now().strftime("%Y%m%d")
BASE_OUT_DIR    = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output", f"eval_{RUN_DATE_STR}"))

DIR_DET_RAW     = os.path.join(BASE_OUT_DIR, "detected_raw")
DIR_DET_OVL     = os.path.join(BASE_OUT_DIR, "detected_overlay")

def ensure_output_dirs():
    for d in (DIR_DET_RAW, DIR_DET_OVL):
        os.makedirs(d, exist_ok=True)


def resolve_model_path():
    primary = os.path.join(
        SCRIPT_DIR, "runs", "detect", "pallet_variant_detection",
        "variant_classifier_yolo26", "weights", "best.pt"
    )
    if os.path.exists(primary):
        return primary
    fallback = os.path.join(
        SCRIPT_DIR, "runs", "detect", "pallet_variant_detection",
        "variant_classifier_v2", "weights", "best.pt"
    )
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(f"Model weights tidak ditemukan di:\n  - {primary}\n  - {fallback}")


# ============= ROI CONFIG (2 MODE: RECT & CUSTOM) =============
roi_mode          = "rect"   # "rect" | "custom"
detect_roi_norm   = None     # (x1, y1, x2, y2) untuk mode "rect"
detect_poly_norm  = None     # [(x, y), ...] untuk mode "custom" (polygon / bentuk abstrak)
capture_line_norm = None     # ((x1, y1), (x2, y2)) untuk mode "custom" (garis lurus bebas/miring)
capture_line_dir  = 1        # 1 = sisi kanan/bawah garis, -1 = sisi kiri/atas (toggle [F])

custom_tool       = "roi"    # "roi" | "line" saat mode "custom"
roi_drawing       = False
roi_start_pt      = None
roi_curr_pt       = None
poly_draft        = []
freehand_dragging = False
freehand_pts      = []
drag_start_pt     = None
line_drawing      = False
line_start_pt     = None
line_curr_pt      = None
mouse_curr_pt     = None
frame_wh          = (1280, 720)


def load_roi_config():
    global roi_mode, detect_roi_norm, detect_poly_norm, capture_line_norm, capture_line_dir
    if os.path.exists(ROI_CONFIG_FILE):
        try:
            with open(ROI_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            mode = data.get("roi_mode", "rect")
            roi_mode = mode if mode in ("rect", "custom") else "rect"

            roi = data.get("detect_roi_norm")
            if isinstance(roi, list) and len(roi) == 4:
                detect_roi_norm = tuple(float(v) for v in roi)

            poly = data.get("detect_poly_norm")
            if isinstance(poly, list) and len(poly) >= 3:
                detect_poly_norm = [(float(p[0]), float(p[1])) for p in poly if len(p) == 2]

            cline = data.get("capture_line_norm")
            if isinstance(cline, list) and len(cline) == 2:
                capture_line_norm = (
                    (float(cline[0][0]), float(cline[0][1])),
                    (float(cline[1][0]), float(cline[1][1])),
                )

            cdir = int(data.get("capture_line_dir", 1))
            capture_line_dir = -1 if cdir < 0 else 1

            print(f"  [ROI] Mode: {roi_mode.upper()} | Rect: {detect_roi_norm} | "
                  f"Poly: {len(detect_poly_norm) if detect_poly_norm else 0} pts | "
                  f"CustomLine: {'SET' if capture_line_norm else 'AUTO'}")
            return
        except Exception as e:
            print(f"  [ROI] Gagal memuat {ROI_CONFIG_FILE}: {e}")
    print("  [ROI] roi_config.json tidak ditemukan / kosong -> pakai FULL FRAME (mode RECT)")


def save_roi_config():
    try:
        payload = {
            "roi_mode": roi_mode,
            "detect_roi_norm": list(detect_roi_norm) if detect_roi_norm else None,
            "detect_poly_norm": [list(p) for p in detect_poly_norm] if detect_poly_norm else None,
            "capture_line_norm": [list(capture_line_norm[0]), list(capture_line_norm[1])] if capture_line_norm else None,
            "capture_line_dir": capture_line_dir,
        }
        with open(ROI_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print(f"  [ROI] Gagal menyimpan {ROI_CONFIG_FILE}: {e}")


def _finalize_polygon_points(pts_px):
    global detect_poly_norm
    fw, fh = frame_wh
    if fw <= 0 or fh <= 0 or len(pts_px) < 3:
        return False
    arr = np.array(pts_px, dtype=np.int32)
    _, _, bw, bh = cv2.boundingRect(arr)
    if bw < 40 or bh < 40 or cv2.contourArea(arr) < 1200:
        print("  [ROI] Bentuk polygon terlalu kecil, dibatalkan.")
        return False
    detect_poly_norm = [
        (round(max(0.0, min(1.0, px / fw)), 4), round(max(0.0, min(1.0, py / fh)), 4))
        for px, py in pts_px
    ]
    save_roi_config()
    print(f"  [ROI] Custom Polygon ROI disimpan ({len(detect_poly_norm)} titik)")
    return True


_roi_ctx_cache = {"key": None, "value": None}


def compute_roi_context(fw, fh):
    """Kembalikan (rx1, ry1, rx2, ry2, poly_pts_px, poly_mask) sesuai roi_mode aktif (di-cache)."""
    poly_key = tuple(detect_poly_norm) if detect_poly_norm else None
    cache_key = (fw, fh, roi_mode, detect_roi_norm, poly_key)
    if _roi_ctx_cache["key"] == cache_key and _roi_ctx_cache["value"] is not None:
        return _roi_ctx_cache["value"]

    res = (0, 0, fw, fh, None, None)
    if roi_mode == "custom" and detect_poly_norm and len(detect_poly_norm) >= 3:
        pts = np.array(
            [[max(0, min(fw - 1, int(px * fw))), max(0, min(fh - 1, int(py * fh)))]
             for px, py in detect_poly_norm],
            dtype=np.int32,
        )
        bx, by, bw, bh = cv2.boundingRect(pts)
        rx1 = max(0, bx)
        ry1 = max(0, by)
        rx2 = min(fw, bx + bw)
        ry2 = min(fh, by + bh)
        if (rx2 - rx1) >= 64 and (ry2 - ry1) >= 64:
            mask = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
            cv2.fillPoly(mask, [pts - np.array([rx1, ry1], dtype=np.int32)], 255)
            res = (rx1, ry1, rx2, ry2, pts, mask)
    elif roi_mode == "rect" and detect_roi_norm is not None:
        rx1 = max(0, int(detect_roi_norm[0] * fw))
        ry1 = max(0, int(detect_roi_norm[1] * fh))
        rx2 = min(fw, int(detect_roi_norm[2] * fw))
        ry2 = min(fh, int(detect_roi_norm[3] * fh))
        if (rx2 - rx1) >= 64 and (ry2 - ry1) >= 64:
            res = (rx1, ry1, rx2, ry2, None, None)

    _roi_ctx_cache["key"] = cache_key
    _roi_ctx_cache["value"] = res
    return res


def _dim_blur_outside_poly(crop_img, poly_mask, dim_factor=0.25, do_blur=True):
    """Redupkan & blur area di luar polygon ROI sebelum masuk YOLO (mode CUSTOM, cepat)."""
    if poly_mask is None or crop_img is None or crop_img.size == 0:
        return crop_img
    if poly_mask.shape[:2] != crop_img.shape[:2]:
        return crop_img
    h, w = crop_img.shape[:2]
    if do_blur:
        small = cv2.resize(crop_img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = crop_img
    if dim_factor < 1.0:
        bg = cv2.convertScaleAbs(bg, alpha=float(dim_factor), beta=0)
    fg = cv2.bitwise_and(crop_img, crop_img, mask=poly_mask)
    bg_masked = cv2.bitwise_and(bg, bg, mask=cv2.bitwise_not(poly_mask))
    return cv2.add(fg, bg_masked)


def compute_capture_line_spec(rx1, ry1, rx2, ry2, fw, fh):
    """
    Kembalikan (ax, ay, nx, ny, p1, p2) untuk garis lurus capture:
      - Mode 'custom' dengan capture_line_norm: garis miring/serong/bebas dari user.
      - Lainnya: garis vertikal lurus di CAPTURE_LINE_RATIO di dalam ROI.
    Normal (nx, ny) menunjuk ke sisi capture.
    """
    if roi_mode == "custom" and capture_line_norm is not None:
        p1 = (
            max(0, min(fw - 1, int(capture_line_norm[0][0] * fw))),
            max(0, min(fh - 1, int(capture_line_norm[0][1] * fh))),
        )
        p2 = (
            max(0, min(fw - 1, int(capture_line_norm[1][0] * fw))),
            max(0, min(fh - 1, int(capture_line_norm[1][1] * fh))),
        )
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        length = (dx * dx + dy * dy) ** 0.5
        if length >= 10.0:
            nx = dy / length
            ny = -dx / length
            # Normal default diarahkan ke kanan (nx > 0), atau ke bawah jika horizontal
            if nx < -1e-6 or (abs(nx) <= 1e-6 and ny < 0.0):
                nx, ny = -nx, -ny
            nx *= float(capture_line_dir)
            ny *= float(capture_line_dir)
            return float(p1[0]), float(p1[1]), nx, ny, p1, p2

    roi_w = max(1, rx2 - rx1)
    lx = int(rx1 + CAPTURE_LINE_RATIO * roi_w)
    p1 = (lx, ry1)
    p2 = (lx, ry2)
    nx = float(capture_line_dir) if roi_mode == "custom" else 1.0
    return float(lx), float(ry1), nx, 0.0, p1, p2


def roi_mouse_callback(event, x, y, flags, param):
    global detect_roi_norm, capture_line_norm
    global roi_drawing, roi_start_pt, roi_curr_pt
    global poly_draft, freehand_dragging, freehand_pts, drag_start_pt
    global line_drawing, line_start_pt, line_curr_pt, mouse_curr_pt

    fw, fh = frame_wh
    if fw <= 0 or fh <= 0:
        return
    x = max(0, min(fw - 1, x))
    y = max(0, min(fh - 1, y))
    mouse_curr_pt = (x, y)

    if roi_mode == "rect":
        if event == cv2.EVENT_LBUTTONDOWN:
            roi_drawing = True
            roi_start_pt = (x, y)
            roi_curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and roi_drawing:
            roi_curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and roi_drawing:
            roi_drawing = False
            roi_curr_pt = (x, y)
            x1, y1 = min(roi_start_pt[0], x), min(roi_start_pt[1], y)
            x2, y2 = max(roi_start_pt[0], x), max(roi_start_pt[1], y)
            if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                detect_roi_norm = (
                    round(max(0.0, x1 / fw), 4),
                    round(max(0.0, y1 / fh), 4),
                    round(min(1.0, x2 / fw), 4),
                    round(min(1.0, y2 / fh), 4),
                )
                save_roi_config()
                print(f"  [ROI] Rect Detect ROI disimpan: {detect_roi_norm}")
            roi_start_pt = None
            roi_curr_pt = None
        return

    # Mode "custom"
    use_line_tool = (custom_tool == "line") or bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
    if use_line_tool and not freehand_dragging and not poly_draft:
        if event == cv2.EVENT_LBUTTONDOWN:
            line_drawing = True
            line_start_pt = (x, y)
            line_curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and line_drawing:
            line_curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and line_drawing:
            line_drawing = False
            line_curr_pt = (x, y)
            dist = ((x - line_start_pt[0]) ** 2 + (y - line_start_pt[1]) ** 2) ** 0.5
            if dist >= 30.0:
                capture_line_norm = (
                    (round(line_start_pt[0] / fw, 4), round(line_start_pt[1] / fh, 4)),
                    (round(x / fw, 4), round(y / fh, 4)),
                )
                save_roi_config()
                print(f"  [LINE] Custom Capture Line disimpan: {capture_line_norm}")
            line_start_pt = None
            line_curr_pt = None
        return

    # Custom ROI tool: klik titik polygon (tutup dgn klik kanan / Enter) ATAU drag freehand abstrak
    if event == cv2.EVENT_LBUTTONDOWN:
        freehand_dragging = True
        drag_start_pt = (x, y)
        freehand_pts = [(x, y)]
    elif event == cv2.EVENT_MOUSEMOVE and freehand_dragging:
        lx, ly = freehand_pts[-1]
        if ((x - lx) ** 2 + (y - ly) ** 2) ** 0.5 >= 12.0:
            freehand_pts.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP and freehand_dragging:
        freehand_dragging = False
        max_drag = max(
            (((px - drag_start_pt[0]) ** 2 + (py - drag_start_pt[1]) ** 2) ** 0.5 for px, py in freehand_pts),
            default=0.0,
        )
        if len(poly_draft) == 0 and len(freehand_pts) >= 5 and max_drag >= 20.0:
            _finalize_polygon_points(freehand_pts)
        else:
            poly_draft.append((x, y))
        freehand_pts = []
        drag_start_pt = None
    elif event == cv2.EVENT_RBUTTONUP:
        if len(poly_draft) >= 3:
            if _finalize_polygon_points(poly_draft):
                poly_draft = []
        elif poly_draft:
            print("  [ROI] Butuh minimal 3 titik untuk menutup polygon!")


# ============= VIDEO CAPTURE (WITH FRAME ID) =============
class ThreadedVideoCapture:
    """Membaca frame RTSP/kamera di background thread dan menandai frame_id asli."""
    def __init__(self, src):
        self.src = src
        self.is_rtsp = isinstance(src, str) and ("rtsp" in src or "http" in src)
        self.lock = threading.Lock()
        self.cap = self._open_capture()
        self.ret = False
        self.frame = None
        self.frame_id = 0
        if self.cap.isOpened():
            ret, frm = self.cap.read()
            if ret and frm is not None:
                self.ret = True
                self.frame = frm
                self.frame_id = 1
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _open_capture(self):
        if self.is_rtsp:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|framedrop;1|max_delay;300000"
            )
            c = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if not c.isOpened():
                c = cv2.VideoCapture(self.src)
            if c.isOpened():
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            src_val = int(self.src) if isinstance(self.src, str) and self.src.isdigit() else self.src
            c = cv2.VideoCapture(src_val, cv2.CAP_DSHOW)
            if not c.isOpened():
                c = cv2.VideoCapture(src_val)
            if c.isOpened():
                c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return c

    def _update(self):
        fail_count = 0
        while self.running:
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                        self.frame_id += 1
                    fail_count = 0
                else:
                    fail_count += 1
                    if fail_count >= 30:
                        print("  [CAM] Stream terputus, mencoba reconnect...")
                        if self.cap is not None:
                            self.cap.release()
                        time.sleep(1.0)
                        self.cap = self._open_capture()
                        fail_count = 0
                    else:
                        time.sleep(0.01)
            else:
                time.sleep(1.0)
                self.cap = self._open_capture()

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None, self.frame_id
            return self.ret, self.frame.copy(), self.frame_id

    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()

    def get(self, prop_id):
        return self.cap.get(prop_id) if self.cap is not None else 0

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()


# ============= ASYNC SAVE & LOGGING WORKER =============
class EvalSaveWorker:
    """Menyimpan gambar raw, overlay, dan log Excel (.xlsx) di background."""
    HEADERS = (
        "Seq", "Timestamp", "Trigger Reason", "Box Count",
        "Dominant Variant", "Class ID", "Avg Confidence",
        "All Detections", "MID Code", "MID Status",
        "Raw File", "Overlay File"
    )

    def __init__(self, mid_reader=None):
        self.mid_reader = mid_reader
        self.last_mid_result = None
        self.xlsx_path = os.path.join(BASE_OUT_DIR, f"eval_log_{RUN_DATE_STR}.xlsx")
        self.wb = None
        self.ws = None
        self._dirty_rows = 0
        self._last_flush_time = time.time()
        self._init_logs()

        self.q = queue.Queue(maxsize=80)
        self.running = True
        self.seq = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _init_logs(self):
        if os.path.exists(self.xlsx_path):
            wb_old = openpyxl.load_workbook(self.xlsx_path)
            ws_old = wb_old.active
            first_row = tuple(c.value for c in ws_old[1]) if ws_old.max_row >= 1 else ()
            if first_row == tuple(self.HEADERS):
                self.wb = wb_old
                self.ws = ws_old
                return
            wb_old.close()
            backup_name = f"eval_log_{RUN_DATE_STR}_prev_{datetime.now().strftime('%H%M%S')}.xlsx"
            os.replace(self.xlsx_path, os.path.join(BASE_OUT_DIR, backup_name))

        self.wb = openpyxl.Workbook()
        self.ws = self.wb.active
        self.ws.append(self.HEADERS)
        self.wb.save(self.xlsx_path)

    def _flush_excel(self, force=False):
        if self.wb is None or self._dirty_rows <= 0:
            return
        if not force and self._dirty_rows < EXCEL_FLUSH_EVERY:
            return
        try:
            self.wb.save(self.xlsx_path)
            self._dirty_rows = 0
            self._last_flush_time = time.time()
        except PermissionError:
            pass
        except Exception as e:
            print(f"  [WARN] Gagal tulis Excel: {e}")

    def enqueue(self, item):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            print("  [WARN] Save queue penuh, capture ini dilewati agar memori aman.")

    def _append_log(self, row):
        if self.ws is not None:
            self.ws.append(row)
            self._dirty_rows += 1
            self._flush_excel(force=False)

    def _run(self):
        while self.running or not self.q.empty():
            try:
                item = self.q.get(timeout=0.2)
            except queue.Empty:
                if self._dirty_rows > 0 and (time.time() - self._last_flush_time) >= 10.0:
                    self._flush_excel(force=True)
                continue

            try:
                self._process_item(item)
            except Exception as e:
                print(f"  [SAVE ERROR] {e}")
            finally:
                self.q.task_done()
        self._flush_excel(force=True)

    def _inspect_mid(self, frame_raw, box_roi, expected_variant=None, allow_fallback=True):
        if self.mid_reader is None:
            return None
        try:
            return self.mid_reader.inspect(
                frame_raw,
                box_roi=box_roi,
                expected_variant=expected_variant,
                allow_fallback=allow_fallback,
            )
        except Exception as e:
            print(f"  [MID ERROR] {e}")
            return None

    def _process_item(self, item):
        self.seq += 1
        now_dt = item["timestamp"]
        ts_str = now_dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        ts_file = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        reason = item["reason"]

        fname = f"{ts_file}_{self.seq:05d}_{reason}.jpg"
        raw_path = os.path.join(DIR_DET_RAW, fname)
        ovl_path = os.path.join(DIR_DET_OVL, fname)

        f_raw = item["raw_frame"]
        f_ovl = item["overlay_frame"]
        dets = item["detections"]
        mid_code = "-"
        mid_status = "-"
        mid_res = None
        target_bx = None

        if dets:
            dom_cls = item["dom_cls"]
            v_name = VARIANT_CONFIG.get(dom_cls, {}).get("name", f"Class_{dom_cls}")
            main_det = max(dets, key=lambda d: d["confidence"])
            target_bx = (int(main_det["x1"]), int(main_det["y1"]), int(main_det["x2"]), int(main_det["y2"]))
            # Pakai allow_fallback=False (Barcode + PaddleOCR saja, bebas lag EasyOCR CPU)
            mid_res = self._inspect_mid(
                f_raw, target_bx, expected_variant=v_name, allow_fallback=False
            )
            if not mid_res or not mid_res.get("mid"):
                tcx = (target_bx[0] + target_bx[2]) / 2.0
                tcy = (target_bx[1] + target_bx[3]) / 2.0
                for prev_f, prev_dets in item.get("retry_frames", []):
                    if not prev_dets:
                        continue
                    best_p = min(
                        prev_dets,
                        key=lambda d: (((d["x1"] + d["x2"]) / 2.0 - tcx) ** 2 + ((d["y1"] + d["y2"]) / 2.0 - tcy) ** 2),
                    )
                    pbx = (int(best_p["x1"]), int(best_p["y1"]), int(best_p["x2"]), int(best_p["y2"]))
                    cand = self._inspect_mid(prev_f, pbx, expected_variant=v_name, allow_fallback=False)
                    if cand and cand.get("mid"):
                        mid_res = cand
                        break

        if mid_res and mid_res.get("mid"):
            mid_code = mid_res.get("mid")
            mid_status = mid_res.get("status", "-")
            self.last_mid_result = mid_res
            if self.mid_reader is not None and target_bx is not None:
                self.mid_reader.draw_hud(f_ovl, mid_res, bbox=target_bx)

        # Simpan raw bersih & overlay
        cv2.imwrite(raw_path, f_raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(ovl_path, f_ovl, [cv2.IMWRITE_JPEG_QUALITY, 90])

        dom_cls_val = item["dom_cls"]
        dom_name = VARIANT_CONFIG.get(dom_cls_val, {}).get("name", f"Class_{dom_cls_val}")
        avg_conf_str = f"{item['dom_conf']:.2%}"
        det_summary = "; ".join(
            f"{VARIANT_CONFIG.get(d['class'], {}).get('name', d['class'])}:{d['confidence']:.0%}"
            for d in dets
        )

        counted_qty = int(item.get("counted_qty", len(dets)))
        row = (
            self.seq,
            ts_str,
            reason,
            counted_qty,
            dom_name,
            dom_cls_val,
            avg_conf_str,
            det_summary,
            mid_code,
            mid_status,
            os.path.relpath(raw_path, BASE_OUT_DIR),
            os.path.relpath(ovl_path, BASE_OUT_DIR),
        )
        self._append_log(row)

        print(
            f"  [CAPTURE #{self.seq:04d}] {reason:14s} | n={len(dets)} | "
            f"{dom_name} ({avg_conf_str}) | MID={mid_code} [{mid_status}]"
        )

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=5.0)
        self._flush_excel(force=True)


# ============= EVENT-DRIVEN ROI TRIGGER =============
class ROIEvalTrigger:
    """
    Auto-capture berbasis Detect ROI tanpa time cooldown:
      - Trigger setelah kondisi bertahan `trigger_frames` frame kamera asli (default 3 frame = 0.2s @ 15 FPS).
      - Per-box tracking di Capture Line + LAG_FLUSH saat box hilang akibat lag.
    """
    def __init__(
        self,
        trigger_frames=5,
        capture_line_ratio=0.50,
        empty_reset_frames=2,
        max_step_px=130.0,
    ):
        self.trigger_frames = trigger_frames
        self.capture_line_ratio = capture_line_ratio
        self.empty_reset_frames = empty_reset_frames
        self.max_step_px = max_step_px

        # State tracking per-box (mendukung 2+ box dempet / sebelahan)
        self.frame_counter = 0
        self.next_track_id = 1
        self.tracks = {}
        self.track_expire_frames = TRACK_EXPIRE_FRAMES
        self.captured_expire_frames = CAPTURED_EXPIRE_FRAMES

    @staticmethod
    def _iou_and_containment(a, b):
        ix1 = max(a["x1"], b["x1"])
        iy1 = max(a["y1"], b["y1"])
        ix2 = min(a["x2"], b["x2"])
        iy2 = min(a["y2"], b["y2"])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0, 0.0
        area_a = max(1.0, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
        area_b = max(1.0, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
        iou = inter / max(1.0, area_a + area_b - inter)
        contain = inter / min(area_a, area_b)
        return iou, contain

    def _dedup_detections(self, detections, iou_thresh=0.45, contain_thresh=0.70):
        """Buang deteksi tumpang-tindih / terkurung pada 1 kardus yang sama, tapi pertahankan 2 kardus dempet."""
        sorted_d = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        kept = []
        for d in sorted_d:
            drop = False
            for k in kept:
                iou, contain = self._iou_and_containment(d, k)
                if iou > iou_thresh or contain > contain_thresh:
                    drop = True
                    break
            if not drop:
                kept.append(d)
        return kept

    @staticmethod
    def _is_bridge_overlap(det, matched_boxes):
        """Deteksi kotak overlap palsu yang menjembatani >=2 box aktif sekaligus."""
        if len(matched_boxes) < 2:
            return False
        area_d = max(1.0, (det["x2"] - det["x1"]) * (det["y2"] - det["y1"]))
        hit_count = 0
        sum_inter = 0.0
        for mb in matched_boxes:
            ix1 = max(det["x1"], mb["x1"])
            iy1 = max(det["y1"], mb["y1"])
            ix2 = min(det["x2"], mb["x2"])
            iy2 = min(det["y2"], mb["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / area_d >= 0.15:
                hit_count += 1
                sum_inter += inter
        return hit_count >= 2 and (sum_inter / area_d) >= 0.45

    @staticmethod
    def get_top_detection_class(detections):
        if not detections:
            return None, 0.0
        best = max(detections, key=lambda d: d["confidence"])
        return best["class"], best["confidence"]

    @staticmethod
    def _vote_track_class(tr):
        weights = {}
        for p_cls, p_conf in tr["recent_preds"]:
            weights[p_cls] = weights.get(p_cls, 0.0) + p_conf
        return max(weights, key=weights.get) if weights else tr["cls"]

    @staticmethod
    def _signed_dist(cx, cy, line_spec):
        ax, ay, nx, ny = line_spec[:4]
        return (cx - ax) * nx + (cy - ay) * ny

    @classmethod
    def _point_past_line(cls, cx, cy, line_spec):
        return cls._signed_dist(cx, cy, line_spec) >= 0.0

    def _resolve_line_spec(self, roi_coords, line_spec=None):
        if line_spec is not None:
            return line_spec
        rx1, ry1, rx2, _ = roi_coords
        lx = rx1 + self.capture_line_ratio * max(1.0, float(rx2 - rx1))
        return (lx, float(ry1), 1.0, 0.0)

    def update(self, detections, roi_coords=None, line_spec=None):
        """Return dict capture event jika waktunya capture, atau None jika tidak."""
        if roi_coords is None:
            roi_coords = (0, 0, 1280, 720)

        self.frame_counter += 1

        # ---- JALUR 1: YOLO MENDETEKSI BOX (PER-BOX TRACKING) ----
        if detections:

            clean_dets = self._dedup_detections(detections)
            spec = self._resolve_line_spec(roi_coords, line_spec)

            # Closest-pair greedy matching dengan arah konveyor (cegah track depan nyambar box belakang)
            nx, ny = spec[2], spec[3]
            pairs = []
            for di, det in enumerate(clean_dets):
                cx = (det["x1"] + det["x2"]) / 2.0
                cy = (det["y1"] + det["y2"]) / 2.0
                for tid, tr in self.tracks.items():
                    dx = cx - tr["cx"]
                    dy = cy - tr["cy"]
                    along = dx * nx + dy * ny
                    # Track yang sudah hilang/captured tidak boleh mundur mengambil box baru di belakangnya
                    min_along = 0.0 if (tr["missing"] > 0 and tr["captured"]) else -MAX_BACKWARD_PX
                    if along < min_along:
                        continue
                    dist = (dx * dx + dy * dy) ** 0.5
                    max_d = 120.0 if (tr["missing"] > 0 and tr["captured"]) else self.max_step_px
                    if dist <= max_d:
                        # Prioritaskan track aktif (missing==0) agar track lama tidak mencuri box baru
                        pairs.append((tr["missing"] > 0, dist, di, tid))
            pairs.sort(key=lambda x: (x[0], x[1]))

            matched_dets = set()
            matched_tids = set()
            for _, _, di, tid in pairs:
                if di in matched_dets or tid in matched_tids:
                    continue
                det = clean_dets[di]
                cx = (det["x1"] + det["x2"]) / 2.0
                cy = (det["y1"] + det["y2"]) / 2.0
                s_val = self._signed_dist(cx, cy, spec)
                tr = self.tracks[tid]
                tr["cx"] = cx
                tr["cy"] = cy
                disp = ((cx - tr["init_cx"]) ** 2 + (cy - tr["init_cy"]) ** 2) ** 0.5
                if disp > tr["max_disp"]:
                    tr["max_disp"] = disp
                tr["min_s"] = min(tr["min_s"], s_val)
                tr["last_s"] = s_val
                tr["cls"] = det["class"]
                tr["conf"] = det["confidence"]
                tr["last_det"] = det
                tr["missing"] = 0
                tr["seen"] += 1
                tr["recent_preds"].append((det["class"], det["confidence"]))
                matched_dets.add(di)
                matched_tids.add(tid)

            # Increment missing; flush jika track belum capture keburu keluar ROI akibat stream lag
            flushed_triggered = []
            expired = []
            for tid, tr in self.tracks.items():
                if tid not in matched_tids:
                    tr["missing"] += 1
                    moved_ok = (tr["max_disp"] >= MIN_TRACK_MOVE_PX) or (tr["seen"] == 1 and tr["conf"] >= LAG_FLUSH_MIN_CONF)
                    if (
                        tr["missing"] == 1
                        and not tr["captured"]
                        and tr["last_s"] >= 0.0
                        and moved_ok
                        and (tr["seen"] >= 2 or tr["conf"] >= LAG_FLUSH_MIN_CONF)
                    ):
                        tr["captured"] = True
                        voted_cls = self._vote_track_class(tr)
                        flushed_triggered.append((voted_cls, tr["conf"], tr["last_det"]))
                    exp_limit = self.captured_expire_frames if tr["captured"] else self.track_expire_frames
                    if tr["missing"] > exp_limit:
                        expired.append(tid)
            for tid in expired:
                del self.tracks[tid]

            # Buat track baru untuk deteksi yang belum punya track (tolak kotak jembatan overlap & blokir duplikat)
            matched_boxes = [clean_dets[i] for i in matched_dets]
            for di, det in enumerate(clean_dets):
                if di in matched_dets:
                    continue
                if self._is_bridge_overlap(det, matched_boxes):
                    continue
                cx = (det["x1"] + det["x2"]) / 2.0
                cy = (det["y1"] + det["y2"]) / 2.0
                s_val = self._signed_dist(cx, cy, spec)
                already_near = any(
                    t["captured"] and t["missing"] == 0 and ((cx - t["cx"]) ** 2 + (cy - t["cy"]) ** 2) ** 0.5 < 60.0
                    for t in self.tracks.values()
                )
                # Seimbang: toleransi deteksi telat s.d. +220 px, tapi blokir sisa box jauh di roller (>220 px)
                pre_captured = (s_val > 220.0) or (s_val >= 0.0 and already_near)
                recent_q = deque(maxlen=CLASS_VOTE_WINDOW)
                recent_q.append((det["class"], det["confidence"]))
                self.tracks[self.next_track_id] = {
                    "cx": cx,
                    "cy": cy,
                    "init_cx": cx,
                    "init_cy": cy,
                    "max_disp": 0.0,
                    "min_s": s_val,
                    "last_s": s_val,
                    "cls": det["class"],
                    "conf": det["confidence"],
                    "last_det": det,
                    "seen": 1,
                    "missing": 0,
                    "captured": pre_captured,
                    "recent_preds": recent_q,
                }
                self.next_track_id += 1

            # Cek setiap track aktif yang melintasi Capture Line, bergerak (bukan objek diam), & voting 4 frame
            newly_triggered = []
            for tid, tr in self.tracks.items():
                if tr["missing"] != 0 or tr["captured"]:
                    continue
                if tr["max_disp"] < MIN_TRACK_MOVE_PX:
                    continue
                # Jika jelas menyeberang dari sebelum garis -> sesudah garis, cukup 2 frame agar tahan frame drop
                req_frames = min(2, self.trigger_frames) if tr["min_s"] < 0.0 else self.trigger_frames
                if tr["seen"] >= req_frames and self._point_past_line(tr["cx"], tr["cy"], spec):
                    tr["captured"] = True
                    voted_cls = self._vote_track_class(tr)
                    newly_triggered.append((voted_cls, tr["conf"]))

            all_triggered = newly_triggered + [(c, cf) for c, cf, _ in flushed_triggered]
            if all_triggered:
                counted_classes = [c for c, _ in all_triggered]
                if len(counted_classes) == 1:
                    dom_cls = counted_classes[0]
                    dom_conf = all_triggered[0][1]
                else:
                    dom_cls, dom_conf = self.get_top_detection_class(clean_dets)
                use_prev_frame = (len(newly_triggered) == 0 and len(flushed_triggered) > 0)
                if len(counted_classes) > 1:
                    reason_str = "MULTI_BOX"
                elif use_prev_frame:
                    reason_str = "LAG_FLUSH"
                else:
                    reason_str = "NEW_BOX"
                return {
                    "reason": reason_str,
                    "counted_classes": counted_classes,
                    "dom_cls": dom_cls,
                    "dom_conf": dom_conf,
                }

            return None

        # ---- JALUR 2: YOLO 0 DETEKSI ----
        flushed_triggered = []
        expired = []
        for tid, tr in self.tracks.items():
            tr["missing"] += 1
            moved_ok = (tr["max_disp"] >= MIN_TRACK_MOVE_PX) or (tr["seen"] == 1 and tr["conf"] >= LAG_FLUSH_MIN_CONF)
            if (
                tr["missing"] == 1
                and not tr["captured"]
                and tr["last_s"] >= 0.0
                and moved_ok
                and (tr["seen"] >= 2 or tr["conf"] >= LAG_FLUSH_MIN_CONF)
            ):
                tr["captured"] = True
                voted_cls = self._vote_track_class(tr)
                flushed_triggered.append((voted_cls, tr["conf"], tr["last_det"]))
            exp_limit = self.captured_expire_frames if tr["captured"] else self.track_expire_frames
            if tr["missing"] > exp_limit:
                expired.append(tid)
        for tid in expired:
            del self.tracks[tid]

        if flushed_triggered:
            counted_classes = [c for c, _, _ in flushed_triggered]
            dom_cls = counted_classes[0]
            dom_conf = flushed_triggered[0][1]
            return {
                "reason": "LAG_FLUSH",
                "counted_classes": counted_classes,
                "dom_cls": dom_cls,
                "dom_conf": dom_conf,
                "flushed_dets": [d for _, _, d in flushed_triggered],
            }

        return None


# ============= OVERLAY RENDERING =============
def _wrap_variant_count_lines(variant_counts, max_width_px, font_scale=0.44, thickness=1):
    items = []
    for cid in sorted((variant_counts or {}).keys()):
        cnt = variant_counts[cid]
        if cnt > 0:
            raw_name = VARIANT_CONFIG.get(cid, {}).get("name", f"Class_{cid}")
            short_name = raw_name.replace("Variant_", "")
            items.append(f"{short_name}:{cnt}")
    if not items:
        return ["Per Variant: Belum ada capture"]

    lines = []
    cur = "Per Variant: " + items[0]
    for item in items[1:]:
        cand = cur + " | " + item
        tw, _ = cv2.getTextSize(cand, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        if tw <= max_width_px:
            cur = cand
        else:
            lines.append(cur)
            cur = "             " + item
    lines.append(cur)
    return lines


def draw_eval_overlay(
    frame, detections, roi_coords,
    mid_result=None, stats_boxes=0, stats_det=0, variant_counts=None,
    poly_pts=None, line_spec=None, show_gui_controls=False
):
    out = frame.copy()
    h, w = out.shape[:2]
    rx1, ry1, rx2, ry2 = roi_coords

    # Gambar Detect ROI sesuai mode (Rectangle atau Custom Polygon)
    if poly_pts is not None:
        cv2.polylines(out, [poly_pts], True, (0, 220, 220), 2)
        for px, py in poly_pts:
            cv2.circle(out, (int(px), int(py)), 3, (0, 255, 255), -1)
        top_pt = min(poly_pts, key=lambda p: p[1])
        cv2.putText(out, "DETECT ROI [CUSTOM]", (int(top_pt[0]) + 6, max(24, int(top_pt[1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 2)
    elif roi_mode == "rect" and detect_roi_norm is not None:
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (0, 220, 220), 2)
        cv2.putText(out, "DETECT ROI [RECT]", (rx1 + 6, max(24, ry1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 2)

    # Gambar 1 Capture Line (lurus: vertikal otomatis di RECT, atau bebas/miring di CUSTOM)
    if line_spec is not None:
        _, _, nx, ny, p1, p2 = line_spec
    else:
        roi_w = max(1, rx2 - rx1)
        lx = int(rx1 + CAPTURE_LINE_RATIO * roi_w)
        nx, ny, p1, p2 = 1.0, 0.0, (lx, ry1), (lx, ry2)

    cv2.line(out, p1, p2, (0, 220, 80), 2)
    mid_x = int((p1[0] + p2[0]) / 2.0)
    mid_y = int((p1[1] + p2[1]) / 2.0)
    arrow_tip = (int(mid_x + nx * 26), int(mid_y + ny * 26))
    cv2.arrowedLine(out, (mid_x, mid_y), arrow_tip, (0, 255, 100), 2, tipLength=0.35)
    cv2.putText(out, "CAPTURE LINE", (min(p1[0], p2[0]) + 6, max(20, min(p1[1], p2[1]) + 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 80), 1)

    # Preview saat menggambar di GUI
    if show_gui_controls:
        if roi_drawing and roi_start_pt and roi_curr_pt:
            cv2.rectangle(out, roi_start_pt, roi_curr_pt, (0, 255, 255), 2)
        if freehand_dragging and len(freehand_pts) >= 2:
            arr_fh = np.array(freehand_pts, dtype=np.int32)
            cv2.polylines(out, [arr_fh], False, (0, 255, 255), 2)
        if poly_draft:
            arr_pd = np.array(poly_draft, dtype=np.int32)
            cv2.polylines(out, [arr_pd], False, (0, 255, 255), 2)
            for px, py in poly_draft:
                cv2.circle(out, (px, py), 4, (0, 255, 255), -1)
            if mouse_curr_pt is not None:
                cv2.line(out, poly_draft[-1], mouse_curr_pt, (0, 200, 255), 1)
        if line_drawing and line_start_pt and line_curr_pt:
            cv2.line(out, line_start_pt, line_curr_pt, (0, 255, 120), 2)

    # Gambar bounding box deteksi YOLO
    for det in detections:
        x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
        cls = det["class"]
        conf = det["confidence"]
        info = VARIANT_CONFIG.get(cls, {})
        color = info.get("color", (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{info.get('name', cls)} {conf:.0%}"
        lsz, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, max(0, y1 - lsz[1] - 8)), (x1 + lsz[0] + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    # Status bar bawah (termasuk total counting per variant)
    vc_lines = _wrap_variant_count_lines(variant_counts, max(200, w - 24))
    extra_h = 22 if show_gui_controls else 0
    panel_h = 58 + 22 * len(vc_lines) + extra_h
    panel_y = max(0, h - panel_h)
    cv2.rectangle(out, (0, panel_y), (w, h), (15, 15, 15), -1)
    mode_tag = f"MODE:{roi_mode.upper()}" + (f" ({custom_tool.upper()})" if roi_mode == "custom" else "")
    cv2.putText(
        out,
        f"AUTO-CAPTURE [{mode_tag}] | Box: {stats_boxes} | Det Cap: {stats_det}",
        (12, panel_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 230), 2
    )
    mid_txt = (
        f"MID: {mid_result.get('mid')} [{mid_result.get('status')}]"
        if (mid_result and mid_result.get("mid")) else "MID: -"
    )
    cv2.putText(
        out,
        mid_txt,
        (12, panel_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1
    )
    for idx, vc_line in enumerate(vc_lines):
        cv2.putText(
            out,
            vc_line,
            (12, panel_y + 72 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 235, 160), 1
        )
    if show_gui_controls:
        if roi_mode == "custom":
            hint = "[M] Mode RECT | [D] ROI Bebas (Klik+Kanan / Drag) | [L] Garis Capture | [F] Flip Arah | [Z] Undo | [X] Reset | [Q] Quit"
        else:
            hint = "[M] Mode CUSTOM (Bebas + Garis Miring) | [Drag] Gambar Rect ROI | [X] Reset | [Q] Quit"
        cv2.putText(
            out,
            hint,
            (12, panel_y + 72 + len(vc_lines) * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1
        )
    return out


# ============= MAIN =============
def parse_args():
    parser = argparse.ArgumentParser(description="Auto-Capture Evaluator (Headless / ROI)")
    parser.add_argument("--gui", action="store_true", help="Tampilkan GUI window (default: headless tanpa GUI)")
    parser.add_argument("--mode", choices=("rect", "custom"), default=None,
                        help="Override mode ROI: rect (persegi) atau custom (bebas + garis miring)")
    parser.add_argument("--source", default=CAMERA_SOURCE, help="RTSP URL atau index webcam (mis. 0)")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold YOLO")
    parser.add_argument("--trigger-frames", type=int, default=TRIGGER_FRAMES, help="Jumlah frame stabil untuk trigger")
    parser.add_argument("--no-mid", action="store_true", help="Nonaktifkan pembacaan MID OCR")
    parser.add_argument("--backend", choices=("auto", "openvino", "pt"), default="auto",
                        help="Runtime model YOLO: auto (CUDA/OpenVINO iGPU/CPU), openvino, atau pt")
    parser.add_argument("--device", default="auto",
                        help="Device inferensi: auto, intel:gpu, intel:cpu, cpu, atau cuda")
    return parser.parse_args()


def _reset_drawing_drafts():
    global roi_drawing, roi_start_pt, roi_curr_pt
    global poly_draft, freehand_dragging, freehand_pts, drag_start_pt
    global line_drawing, line_start_pt, line_curr_pt
    roi_drawing = False
    roi_start_pt = None
    roi_curr_pt = None
    poly_draft = []
    freehand_dragging = False
    freehand_pts = []
    drag_start_pt = None
    line_drawing = False
    line_start_pt = None
    line_curr_pt = None


def _handle_gui_key(key):
    """Handle tombol kontrol GUI. Return True jika user minta quit."""
    global roi_mode, custom_tool, detect_roi_norm, detect_poly_norm
    global capture_line_norm, capture_line_dir, poly_draft

    if key in (ord("q"), ord("Q")):
        return True
    if key in (ord("m"), ord("M")):
        roi_mode = "custom" if roi_mode == "rect" else "rect"
        _reset_drawing_drafts()
        save_roi_config()
        print(f"  [MODE] Beralih ke mode: {roi_mode.upper()}")
    elif key in (ord("d"), ord("D")) and roi_mode == "custom":
        custom_tool = "roi"
        _reset_drawing_drafts()
        print("  [TOOL] Custom ROI Bebas (klik titik lalu Klik Kanan/Enter, ATAU drag freehand)")
    elif key in (ord("l"), ord("L")) and roi_mode == "custom":
        custom_tool = "line"
        _reset_drawing_drafts()
        print("  [TOOL] Gambar Garis Capture Lurus (drag bebas, boleh miring/serong)")
    elif key in (ord("f"), ord("F")):
        capture_line_dir = -capture_line_dir
        save_roi_config()
        print(f"  [LINE] Arah panah capture dibalik (dir={capture_line_dir})")
    elif key in (13, 10) and roi_mode == "custom" and poly_draft:
        if len(poly_draft) >= 3 and _finalize_polygon_points(poly_draft):
            poly_draft = []
        else:
            print("  [ROI] Butuh minimal 3 titik untuk menutup polygon!")
    elif key in (ord("z"), ord("Z"), 8) and roi_mode == "custom" and poly_draft:
        poly_draft.pop()
    elif key == 27 and roi_mode == "custom" and poly_draft:
        poly_draft = []
        print("  [ROI] Draft polygon dibatalkan")
    elif key in (ord("x"), ord("X")):
        _reset_drawing_drafts()
        if roi_mode == "custom":
            detect_poly_norm = None
            capture_line_norm = None
            print("  [ROI] Custom Polygon & Garis Capture dihapus")
        else:
            detect_roi_norm = None
            print("  [ROI] Rect Detect ROI dihapus (Full Frame)")
        save_roi_config()
    return False


def main():
    global ENABLE_FP16, roi_mode, frame_wh

    args = parse_args()
    from ultralytics import YOLO
    try:
        from mid_reader import MIDReader
        has_mid_reader = True
    except ImportError:
        MIDReader = None
        has_mid_reader = False

    ensure_output_dirs()
    show_gui = args.gui
    conf_thresh = args.conf
    trigger_frames = max(1, args.trigger_frames)
    use_mid = AUTO_MID_READ and (not args.no_mid) and has_mid_reader

    model_path = resolve_model_path()
    load_roi_config()
    if args.mode in ("rect", "custom"):
        roi_mode = args.mode

    print("=" * 68)
    print("PALLET VARIANT EVAL AUTO-CAPTURE")
    print("=" * 68)
    print(f"  Mode         : {'GUI' if show_gui else 'HEADLESS (tanpa window)'}")
    print(f"  ROI Mode     : {roi_mode.upper()}")
    print(f"  Model        : {model_path}")
    print(f"  Camera       : {args.source}")
    print(f"  Confidence   : {conf_thresh}")
    print(f"  Trigger      : {trigger_frames} frame asli + Capture Line (tanpa cooldown)")
    print(f"  MID OCR      : {'ON' if use_mid else 'OFF'}")
    print(f"  Output Dir   : {BASE_OUT_DIR}")
    print("=" * 68)

    rt = resolve_yolo_runtime(
        model_path,
        backend=args.backend,
        device=args.device,
        imgsz=640,
    )
    infer_device = rt["device"]
    ENABLE_FP16 = rt["use_half"]
    print(f"  [DEVICE] {rt['desc']} | Weight: {os.path.basename(os.path.normpath(rt['model_path']))}")
    model = YOLO(rt["model_path"], task="detect")
    warmup_yolo_model(model, imgsz=640, device=infer_device, use_half=ENABLE_FP16)

    mid_reader = None
    if use_mid:
        try:
            mid_reader = MIDReader(
                use_barcode=True,
                use_ocr=True,
                ocr_gpu=False,
                detector_backend=args.backend,
                detector_device=args.device,
            )
            if mid_reader.use_ocr:
                mid_reader._init_ocr()
            print("  [MID] Hybrid Barcode + PaddleOCR aktif (tanpa EasyOCR fallback agar bebas lag)")
        except Exception as e:
            print(f"  [WARN] MIDReader gagal diinisialisasi: {e}")
            mid_reader = None

    cap = ThreadedVideoCapture(args.source)
    if not cap.isOpened():
        print(f"  [ERROR] Gagal membuka kamera: {args.source}")
        sys.exit(1)

    save_worker = EvalSaveWorker(mid_reader=mid_reader)
    trigger_mgr = ROIEvalTrigger(
        trigger_frames=trigger_frames,
        capture_line_ratio=CAPTURE_LINE_RATIO,
        empty_reset_frames=EMPTY_RESET_FRAMES,
        max_step_px=MAX_FRAME_STEP_PX,
    )

    stop_requested = False

    def _handle_sigint(sig, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sigint)

    window_name = "Pallet Eval Auto-Capture"
    if show_gui:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        cv2.setMouseCallback(window_name, roi_mouse_callback)
        print("\n  [GUI] [M] Switch Mode (RECT/CUSTOM) | [D] ROI Bebas | [L] Garis Capture | [F] Flip Arah | [X] Reset | [Q] Quit\n")
    else:
        print("\n  [HEADLESS] Berjalan di background... Tekan Ctrl+C untuk berhenti.\n")

    last_frame_id = -1
    recent_frames = deque(maxlen=MID_RETRY_FRAMES)
    stats_boxes = 0
    stats_det = 0
    variant_counts = {cid: 0 for cid in VARIANT_CONFIG}
    frames_processed = 0
    fps_window_start = time.time()
    last_heartbeat = time.time()

    try:
        while not stop_requested:
            ret, frame, frame_id = cap.read()
            if not ret or frame is None or frame_id == last_frame_id:
                if show_gui:
                    if _handle_gui_key(cv2.waitKey(10) & 0xFF):
                        break
                else:
                    time.sleep(0.005)
                continue

            last_frame_id = frame_id
            frames_processed += 1
            fh, fw = frame.shape[:2]
            frame_wh = (fw, fh)

            rx1, ry1, rx2, ry2, poly_pts_px, poly_mask = compute_roi_context(fw, fh)
            line_spec = compute_capture_line_spec(rx1, ry1, rx2, ry2, fw, fh)

            valid_roi = (rx2 - rx1 >= 64) and (ry2 - ry1 >= 64)
            infer_img = frame[ry1:ry2, rx1:rx2] if valid_roi else frame
            off_x, off_y = (rx1, ry1) if valid_roi else (0, 0)

            # Downscale crop ke max 640px sebelum dimming/YOLO agar jauh lebih ringan di CPU
            ih, iw = infer_img.shape[:2]
            yolo_scale = min(1.0, 640.0 / float(max(iw, ih)))
            if yolo_scale < 1.0:
                yw, yh = max(64, int(iw * yolo_scale)), max(64, int(ih * yolo_scale))
                yolo_base = cv2.resize(infer_img, (yw, yh), interpolation=cv2.INTER_AREA)
                yolo_mask = (
                    cv2.resize(poly_mask, (yw, yh), interpolation=cv2.INTER_NEAREST)
                    if (valid_roi and poly_mask is not None) else None
                )
            else:
                yolo_base = infer_img
                yolo_mask = poly_mask if (valid_roi and poly_mask is not None) else None

            yolo_img = (
                _dim_blur_outside_poly(
                    yolo_base,
                    yolo_mask,
                    dim_factor=DIM_OUTSIDE_POLY_FACTOR,
                    do_blur=BLUR_OUTSIDE_POLY,
                )
                if yolo_mask is not None else yolo_base
            )

            predict_kwargs = {
                "conf": conf_thresh,
                "verbose": False,
                "imgsz": 640,
            }
            if infer_device is not None:
                predict_kwargs["device"] = infer_device
            if ENABLE_FP16:
                predict_kwargs["half"] = True

            results = model(yolo_img, **predict_kwargs)
            inv_yolo_scale = 1.0 / yolo_scale if yolo_scale < 1.0 else 1.0
            detections = []
            for result in results:
                for box in result.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                    x1 = bx1 * inv_yolo_scale + off_x
                    y1 = by1 * inv_yolo_scale + off_y
                    x2 = bx2 * inv_yolo_scale + off_x
                    y2 = by2 * inv_yolo_scale + off_y
                    bw_n = (x2 - x1) / float(fw)
                    bh_n = (y2 - y1) / float(fh)
                    area_n = bw_n * bh_n
                    aspect = bw_n / max(1e-6, bh_n)
                    if (
                        bw_n < MIN_BOX_W_NORM
                        or bh_n < MIN_BOX_H_NORM
                        or area_n > MAX_BOX_AREA_NORM
                        or aspect < MIN_BOX_ASPECT
                        or aspect > MAX_BOX_ASPECT
                    ):
                        continue
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    if poly_pts_px is not None:
                        if cv2.pointPolygonTest(poly_pts_px, (float(cx), float(cy)), False) < 0:
                            continue
                    elif roi_mode == "rect" and detect_roi_norm is not None:
                        cx_n = cx / fw
                        cy_n = cy / fh
                        if not (
                            detect_roi_norm[0] <= cx_n <= detect_roi_norm[2]
                            and detect_roi_norm[1] <= cy_n <= detect_roi_norm[3]
                        ):
                            continue
                    detections.append({
                        "x1": float(x1), "y1": float(y1),
                        "x2": float(x2), "y2": float(y2),
                        "confidence": float(box.conf[0]),
                        "class": int(box.cls[0]),
                    })

            recent_frames.append((frame, list(detections)))

            # Cek trigger auto-capture (Capture Line + stabil N frame)
            event = trigger_mgr.update(
                detections,
                roi_coords=(rx1, ry1, rx2, ry2),
                line_spec=line_spec,
            )

            if event is not None:
                reason = event["reason"]
                stats_det += 1
                counted_list = event.get("counted_classes") or [event["dom_cls"]]
                counted_qty = len(counted_list)
                for c_id in counted_list:
                    variant_counts[c_id] = variant_counts.get(c_id, 0) + 1
                    stats_boxes += 1

                cap_frame = frame
                cap_dets = list(detections)
                retry_snaps = [(rf, rd) for rf, rd in list(recent_frames)[-2::-1]]
                if reason == "LAG_FLUSH" and len(recent_frames) >= 2:
                    prev_f, prev_dets = list(recent_frames)[-2]
                    if prev_dets:
                        cap_frame = prev_f
                        cap_dets = list(prev_dets)
                        retry_snaps = []
                elif reason == "LAG_FLUSH" and event.get("flushed_dets"):
                    cap_dets = list(event["flushed_dets"])

                ovl_img = draw_eval_overlay(
                    cap_frame, cap_dets, (rx1, ry1, rx2, ry2),
                    mid_result=None,
                    stats_boxes=stats_boxes, stats_det=stats_det,
                    variant_counts=variant_counts,
                    poly_pts=poly_pts_px, line_spec=line_spec, show_gui_controls=False,
                )
                save_worker.enqueue({
                    "timestamp": datetime.now(),
                    "reason": reason,
                    "raw_frame": cap_frame.copy(),
                    "overlay_frame": ovl_img,
                    "detections": cap_dets,
                    "counted_qty": counted_qty,
                    "dom_cls": event["dom_cls"],
                    "dom_conf": event["dom_conf"],
                    "retry_frames": retry_snaps,
                })

            if show_gui:
                disp = draw_eval_overlay(
                    frame, detections, (rx1, ry1, rx2, ry2),
                    mid_result=save_worker.last_mid_result,
                    stats_boxes=stats_boxes, stats_det=stats_det,
                    variant_counts=variant_counts,
                    poly_pts=poly_pts_px, line_spec=line_spec, show_gui_controls=True,
                )
                cv2.imshow(window_name, disp)
                if _handle_gui_key(cv2.waitKey(1) & 0xFF):
                    break

            # Heartbeat tiap 60 detik
            now_t = time.time()
            if (now_t - last_heartbeat) >= 60.0:
                elapsed = max(0.1, now_t - fps_window_start)
                real_fps = frames_processed / elapsed
                print(
                    f"  [{datetime.now().strftime('%H:%M:%S')}] ALIVE | "
                    f"Cam FPS: {real_fps:.1f} | Box: {stats_boxes} | Detected Cap: {stats_det}"
                )
                frames_processed = 0
                fps_window_start = now_t
                last_heartbeat = now_t

    finally:
        print("\n  Menghentikan proses dengan rapi...")
        save_worker.stop()
        cap.release()
        if show_gui:
            cv2.destroyAllWindows()

        print("\n" + "=" * 68)
        print("EVAL AUTO-CAPTURE SUMMARY")
        print("=" * 68)
        print(f"  Total Box Counted : {stats_boxes}")
        print(f"  Detected Captures : {stats_det}")
        for cid in sorted(variant_counts.keys()):
            if variant_counts[cid] > 0:
                v_name = VARIANT_CONFIG.get(cid, {}).get("name", f"Class_{cid}")
                print(f"    - {v_name:28s}: {variant_counts[cid]}")
        print(f"  Output Folder     : {BASE_OUT_DIR}")
        print(f"  Log Excel         : {save_worker.xlsx_path}")
        print("=" * 68)


if __name__ == "__main__":
    main()
