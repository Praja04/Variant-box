# -*- coding: utf-8 -*-
"""
Pallet Variant Detector v2 — YOLO26 Edition
Upgrade dari YOLOv8 ke YOLO26 (NMS-Free, MuSGD, STAL)
Dengan:
  - Weighted Voting (confidence-based smoothing)
  - Test-Time Augmentation (TTA) toggle [A]
  - FP16 inference jika GPU tersedia
Variant:
  [0] Sachet_20gr_LunchBox : 14 box/layer x 6 layer = 84 box
  [1] Variant_YB77         : 20 box/layer x 6 layer = 120 box
  [2] Variant_BB725        : 13 box/layer x 7 layer = 91 box
By: Yaser Ali Husen (v2 → YOLO26 upgrade)
"""

import cv2
import numpy as np
from datetime import datetime
from collections import deque, Counter
import openpyxl
import os
import sys
import json
import time
import threading
from ultralytics import YOLO

# Setup path ke modul python (untuk mid_reader)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'python'))
if PYTHON_DIR not in sys.path:
    sys.path.append(PYTHON_DIR)

try:
    from mid_reader import MIDReader
    HAS_MID_READER = True
except ImportError:
    HAS_MID_READER = False

# ============= CONFIGURATION =============
VARIANT_CONFIG = {
    0: {
        'name':          'Sachet_20gr_LunchBox',
        'description':   'Sachet 20gr Lunch Box',
        'box_per_layer': 14,
        'total_layers':  6,
        'total_boxes':   84,
        'color':         (0, 200, 80)
    },
    1: {
        'name':          'Variant_YB77',
        'description':   'Variant YB 77',
        'box_per_layer': 20,
        'total_layers':  6,
        'total_boxes':   120,
        'color':         (0, 165, 255)
    },
    2: {
        'name':          'Variant_BB725',
        'description':   'Variant BB 725',
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   91,
        'color':         (80, 80, 255)
    },
    3: {
        'name':          'Variant_YB_P_700_G',
        'description':   'Variant YB P 700 G',
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   91,
        'color':         (0, 220, 0)
    },
    4: {
        'name':          'Variant_BB_P_270G_H',
        'description':   'Variant BB P 270G H',
        'box_per_layer': 11,
        'total_layers':  7,
        'total_boxes':   77,
        'color':         (255, 120, 0)
    },
    5: {
        'name':          'Variant_YB_P_700G_NONPROMO',
        'description':   'Variant YB P 700G NON PROMO',
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   91,
        'color':         (0, 0, 255)
    },
    6: {
        'name':          'Variant_YB_P_550G_H',
        'description':   'Variant YB P 550G H',
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   91,
        'color':         (180, 50, 0)
    },
    7: {
        'name':          'Variant_YB_P_250_G',
        'description':   'Variant YB P 250 G',
        'box_per_layer': 11,
        'total_layers':  8,
        'total_boxes':   88,
        'color':         (0, 140, 255)
    },
    8: {
        'name':          'Variant_BB_P_77G_H_N',
        'description':   'Variant BB P 77G H N',
        'box_per_layer': 20,
        'total_layers':  6,
        'total_boxes':   120,
        'color':         (200, 50, 180)
    },
    9: {
        'name':          'Variant_YB_P_1000G',
        'description':   'Variant YB P 1000G',
        'box_per_layer': 11,
        'total_layers':  5,
        'total_boxes':   55,
        'color':         (180, 105, 255)
    }
}

# ── Aturan susunan palet yang VALID ──────────────────────────
# Sesuaikan expected_sequence dengan aturan gudang/produksi kamu.
# Urutan class_id dari BAWAH ke ATAS palet.
# Contoh di bawah: layer bawah BB725 (2), layer atas YB77 (1)
STACKING_RULES = {
    'mode':              'sequence',  # 'sequence' = urutan tertentu, 'any' = bebas selama sama
    'expected_sequence': [2, 1],      # BB725 bawah → YB77 atas  ← SESUAIKAN INI
    'allow_single':      True,        # True = 1 variant saja dianggap valid
    'min_confidence':    0.5,
    'row_tolerance_px':  60,
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(SCRIPT_DIR, 'runs', 'detect', 'pallet_variant_detection', 'variant_classifier_yolo26', 'weights', 'best.pt')
if not os.path.exists(MODEL_PATH):
    # Fallback ke model v2 lama jika YOLO26 belum di-train
    MODEL_PATH_FALLBACK = os.path.join(SCRIPT_DIR, 'runs', 'detect', 'pallet_variant_detection', 'variant_classifier_v2', 'weights', 'best.pt')
    if os.path.exists(MODEL_PATH_FALLBACK):
        MODEL_PATH = MODEL_PATH_FALLBACK
        print(f"  [INFO] Menggunakan model weights: {MODEL_PATH}")
    else:
        print(f"  Model tidak ditemukan di:")
        print(f"    - {MODEL_PATH}")
        print(f"    - {MODEL_PATH_FALLBACK}")
        print("  Pastikan path MODEL_PATH sesuai dengan lokasi best.pt kamu.")
        exit(1)

# Kamera Source:
#   - Webcam : 0 (laptop) atau 1 (USB eksternal)
#   - CCTV   : "rtsp://admin:1q2w3e4r@10.11.9.128:554/Streaming/Channels/101"
CAMERA_SOURCE        = "rtsp://admin:1q2w3e4r@10.11.9.128:554/Streaming/Channels/101"
CONFIDENCE_THRESHOLD = 0.30     # ↑ dari 0.40 — YOLO26 confidence lebih terpercaya
SMOOTHING_FRAMES     = 7        # ↑ dari 5  — lebih stabil
ENABLE_TTA           = False    # Test-Time Augmentation (toggle via [A])
ENABLE_FP16          = True     # FP16 inference — auto-disable jika CPU
AUTO_MID_READ        = True     # Auto-read MID fleksibel mengikuti box yang terdeteksi
MID_VOTE_WINDOW      = 7        # Jumlah frame maksimal untuk voting MID
MID_READ_INTERVAL    = 0.35     # Jeda antar baca MID (0.35s agar CPU tidak penuh 100% & video tetap lancar)
ENABLE_BOX_COUNTER   = True     # Hitung otomatis box yang melewati Garis Count (statis)
COUNT_LINE_X_NORM    = 0.65     # Posisi garis hitung vertikal (0.0 - 1.0 dari lebar frame, kanan depan)
ROI_CONFIG_FILE      = os.path.join(SCRIPT_DIR, "roi_config.json")
OUTPUT_PATH          = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============= GLOBAL STATE =============
total_detections    = 0
variant_counts      = {i: 0 for i in range(len(VARIANT_CONFIG))}
detection_buffer    = deque(maxlen=SMOOTHING_FRAMES)
counted_total       = 0
counted_per_variant = {i: 0 for i in range(len(VARIANT_CONFIG))}
count_flash_frames  = 0

# ============= ROI INTERAKTIF (AUTO-SAVE) & BOX COUNTER =============
detect_roi_norm = None  # (x1, y1, x2, y2) ternormalisasi 0.0 - 1.0, None = full frame
roi_drawing     = False
roi_start_pt    = None
roi_curr_pt     = None
frame_wh        = (1280, 720)


def load_roi_config():
    global detect_roi_norm
    if os.path.exists(ROI_CONFIG_FILE):
        try:
            with open(ROI_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            roi = data.get("detect_roi_norm")
            if isinstance(roi, list) and len(roi) == 4:
                detect_roi_norm = tuple(float(v) for v in roi)
                print(f"  [ROI] Loaded saved Detect ROI: {detect_roi_norm}")
        except Exception as e:
            print(f"  [ROI] Gagal memuat {ROI_CONFIG_FILE}: {e}")


def save_roi_config():
    try:
        with open(ROI_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"detect_roi_norm": list(detect_roi_norm) if detect_roi_norm else None}, f, indent=2)
    except Exception as e:
        print(f"  [ROI] Gagal menyimpan {ROI_CONFIG_FILE}: {e}")


def roi_mouse_callback(event, x, y, flags, param):
    global detect_roi_norm, roi_drawing, roi_start_pt, roi_curr_pt
    fw, fh = frame_wh
    if fw <= 0 or fh <= 0:
        return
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
            print(f"  [ROI] Detect ROI disimpan: {detect_roi_norm}")
        roi_start_pt = None
        roi_curr_pt = None


class BoxLineCounter:
    """
    Penghitung kardus anti-skip & anti-double-count:
    1. IoU Deduplication: buang box ganda yang tumpang tindih pada 1 kardus (anti double-count)
    2. Jarak tracking adaptif (max_dist_px=260): tahan terhadap frame drop / box cepat (anti-skip)
    3. Deteksi 2 box dempet: jika lebar box >= 1.65x lebar normal, otomatis dihitung sesuai jumlahnya
    """
    def __init__(self, line_x_norm=0.72, max_dist_px=260, expire_sec=2.0):
        self.line_x_norm = line_x_norm
        self.max_dist_px = max_dist_px
        self.expire_sec  = expire_sec
        self.next_id     = 1
        self.tracks      = {}
        self.normal_w    = None

    def reset(self):
        self.tracks.clear()
        self.next_id = 1
        self.normal_w = None

    @staticmethod
    def _iou(a, b):
        ix1 = max(a['x1'], b['x1'])
        iy1 = max(a['y1'], b['y1'])
        ix2 = min(a['x2'], b['x2'])
        iy2 = min(a['y2'], b['y2'])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (a['x2'] - a['x1']) * (a['y2'] - a['y1']))
        area_b = max(1.0, (b['x2'] - b['x1']) * (b['y2'] - b['y1']))
        return inter / min(area_a, area_b)  # containment / overlap ratio

    def _dedup_detections(self, detections, iou_thresh=0.45):
        """Gabungkan/hapus deteksi ganda pada kardus yang sama (class-agnostic)."""
        sorted_d = sorted(detections, key=lambda d: d['confidence'], reverse=True)
        kept = []
        for d in sorted_d:
            if any(self._iou(d, k) > iou_thresh for k in kept):
                continue
            kept.append(d)
        return kept

    def _calc_count_qty(self, box_w):
        """Hitung berapa box di dalam 1 bounding box (1 jika normal, 2+ jika dempet)."""
        if self.normal_w is None:
            self.normal_w = box_w
            return 1
        if box_w >= 1.65 * self.normal_w:
            return min(3, max(2, int(round(box_w / self.normal_w))))
        # Update EMA lebar normal hanya dari box tunggal
        if 0.65 * self.normal_w <= box_w <= 1.45 * self.normal_w:
            self.normal_w = 0.85 * self.normal_w + 0.15 * box_w
        return 1

    def update(self, detections, frame_w, current_mid_result=None):
        global counted_total, count_flash_frames
        now = time.time()
        line_x = self.line_x_norm * frame_w

        # 1. Hapus deteksi tumpang tindih pada 1 box yang sama
        clean_dets = self._dedup_detections(detections)

        # 2. Hapus track yang sudah lama hilang
        expired = [tid for tid, t in self.tracks.items() if (now - t['last_seen']) > self.expire_sec]
        for tid in expired:
            del self.tracks[tid]

        new_events = []
        used_tracks = set()

        for det in clean_dets:
            cx = (det['x1'] + det['x2']) / 2.0
            cy = (det['y1'] + det['y2']) / 2.0
            bw = det['x2'] - det['x1']
            cls = det['class']

            # Cari track terdekat (batasi beda Y <= 90px agar tidak tertukar baris)
            best_tid = None
            best_dist = self.max_dist_px
            for tid, tr in self.tracks.items():
                if tid in used_tracks:
                    continue
                if abs(cy - tr['cy']) > 90:
                    continue
                dist = ((cx - tr['cx']) ** 2 + (cy - tr['cy']) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid

            if best_tid is not None:
                tr = self.tracks[best_tid]
                prev_cx = tr['cx']
                tr['cx'] = cx
                tr['cy'] = cy
                tr['w']  = bw
                tr['cls'] = cls
                tr['last_seen'] = now
                used_tracks.add(best_tid)

                # Trigger tepat saat melintasi garis hitung (kiri -> kanan)
                if not tr['counted'] and prev_cx < line_x <= cx:
                    qty = self._calc_count_qty(bw)
                    tr['counted'] = True
                    counted_total += qty
                    counted_per_variant[cls] = counted_per_variant.get(cls, 0) + qty
                    count_flash_frames = 8
                    new_events.append((cls, qty, counted_total))
            else:
                # Track baru: jika muncul tepat di zona sesudah garis (0..90px) akibat frame skip
                # dan tidak ada track counted di dekatnya, tetap hitung agar tidak ke-skip!
                already_near = any(
                    t['counted'] and abs(cx - t['cx']) < 120 and abs(cy - t['cy']) < 90
                    for t in self.tracks.values()
                )
                is_just_crossed = (line_x <= cx <= line_x + 90) and not already_near
                if is_just_crossed:
                    qty = self._calc_count_qty(bw)
                    counted_total += qty
                    counted_per_variant[cls] = counted_per_variant.get(cls, 0) + qty
                    count_flash_frames = 8
                    new_events.append((cls, qty, counted_total))
                    pre_counted = True
                else:
                    # Jika muncul jauh di kanan (> line_x + 90), anggap palet statis (jangan dihitung)
                    pre_counted = (cx > line_x + 90)

                self.tracks[self.next_id] = {
                    'cx': cx, 'cy': cy, 'w': bw, 'cls': cls,
                    'counted': pre_counted,
                    'last_seen': now
                }
                used_tracks.add(self.next_id)
                self.next_id += 1

        for cls_id, qty, total_now in new_events:
            v_name = VARIANT_CONFIG.get(cls_id, {}).get('name', '?')
            m_txt = current_mid_result.get('mid') if current_mid_result else '-'
            tag = f" (+{qty} box dempet)" if qty > 1 else ""
            print(f"  [COUNT +{qty}]{tag} Total Box: {total_now} | {v_name} | MID: {m_txt}")


load_roi_config()
box_counter = BoxLineCounter(line_x_norm=COUNT_LINE_X_NORM) if ENABLE_BOX_COUNTER else None

# ============= EXCEL SETUP =============
excel_file = os.path.join(OUTPUT_PATH,
    f"variant_detection_{datetime.now().strftime('%Y%m%d')}.xlsx")
if not os.path.exists(excel_file):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append((
        "Timestamp", "Detected Variant", "Class ID", "Confidence",
        "Box/Layer", "Total Layers", "Total Boxes",
        "Stacking Valid", "Stacking Detail", "MID Code", "MID Status", "Notes"
    ))
    wb.save(excel_file)

excel_lock = threading.Lock()

def log_to_excel(variant_id, confidence, valid, detail, notes="", mid_code="-", mid_status="-"):
    try:
        with excel_lock:
            wb   = openpyxl.load_workbook(excel_file)
            ws   = wb.active
            info = VARIANT_CONFIG.get(variant_id, {})
            ws.append((
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                info.get('name', f'Unknown ({variant_id})'),
                variant_id,
                f"{confidence:.2%}",
                info.get('box_per_layer', 'N/A'),
                info.get('total_layers',  'N/A'),
                info.get('total_boxes',   'N/A'),
                "VALID" if valid else "INVALID",
                detail,
                mid_code,
                mid_status,
                notes
            ))
            wb.save(excel_file)
    except PermissionError:
        print(f"  [WARN] Gagal simpan ke Excel ({excel_file}): tutup file Excel terlebih dahulu!")

# ============= WEIGHTED SMOOTHING =============
def get_smoothed_detections(new_detections):
    """Smoothing dengan weighted voting berdasarkan confidence."""
    detection_buffer.append(new_detections)
    if not detection_buffer:
        return []
    all_classes = []
    for frame_dets in detection_buffer:
        for d in frame_dets:
            if d['confidence'] >= STACKING_RULES['min_confidence']:
                all_classes.append(d['class'])
    return all_classes

def get_weighted_dominant_class(detections):
    """Menentukan kelas dominan menggunakan weighted voting (confidence-based).
    Lebih akurat daripada simple counting karena deteksi dengan
    confidence tinggi punya bobot lebih besar."""
    if not detections:
        return None, 0.0
    # Akumulasi confidence per kelas
    class_weights = {}
    class_counts  = {}
    for d in detections:
        cls  = d['class']
        conf = d['confidence']
        class_weights[cls] = class_weights.get(cls, 0.0) + conf
        class_counts[cls]  = class_counts.get(cls, 0) + 1
    # Kelas dengan total confidence tertinggi menang
    best_cls = max(class_weights, key=class_weights.get)
    avg_conf = class_weights[best_cls] / class_counts[best_cls]
    return best_cls, avg_conf

# ============= STACKING VALIDATION =============
def group_detections_by_row(detections, tolerance_px=None):
    if tolerance_px is None:
        tolerance_px = STACKING_RULES['row_tolerance_px']
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: (d['y1'] + d['y2']) / 2)
    rows        = []
    current_row = [sorted_dets[0]]

    for det in sorted_dets[1:]:
        cy     = (det['y1'] + det['y2']) / 2
        row_cy = sum((d['y1'] + d['y2']) / 2 for d in current_row) / len(current_row)
        if abs(cy - row_cy) <= tolerance_px:
            current_row.append(det)
        else:
            rows.append(sorted(current_row, key=lambda d: d['x1']))
            current_row = [det]

    rows.append(sorted(current_row, key=lambda d: d['x1']))
    # Sort dari bawah ke atas (y besar = bawah)
    rows.sort(key=lambda r: sum((d['y1']+d['y2'])/2 for d in r) / len(r), reverse=True)
    return rows

def validate_stacking(detections):
    confident_dets = [d for d in detections
                      if d['confidence'] >= STACKING_RULES['min_confidence']]
    if not confident_dets:
        return False, "Tidak ada deteksi dengan confidence cukup", []

    rows = group_detections_by_row(confident_dets)
    if not rows:
        return False, "Tidak ada baris terdeteksi", []

    mode = STACKING_RULES['mode']

    # Single variant
    if STACKING_RULES['allow_single'] and len(rows) == 1:
        cls = Counter([d['class'] for d in rows[0]])
        if len(cls) == 1:
            only_cls = list(cls.keys())[0]
            info     = VARIANT_CONFIG.get(only_cls, {})
            n        = sum(cls.values())
            bpl      = info.get('box_per_layer', '?')
            return (True,
                    f"Single: {info.get('name','?')} — {n} kardus "
                    f"(valid layer: kelipatan {bpl})",
                    rows)

    # Mode sequence
    if mode == 'sequence':
        expected = STACKING_RULES['expected_sequence']
        if len(rows) < len(expected):
            return (False,
                    f"Kurang layer: {len(rows)} baris, diharapkan {len(expected)}",
                    rows)
        issues = []
        for i, (row, exp_cls) in enumerate(zip(rows, expected)):
            dominant = Counter([d['class'] for d in row]).most_common(1)[0][0]
            exp_info = VARIANT_CONFIG.get(exp_cls, {})
            act_info = VARIANT_CONFIG.get(dominant, {})
            if dominant != exp_cls:
                issues.append(
                    f"Layer {i+1}: expect {exp_info.get('name','?')} "
                    f"-> dapat {act_info.get('name','?')}"
                )
        if issues:
            return False, " | ".join(issues), rows
        return True, f"{len(rows)} layer sesuai urutan yang ditentukan", rows

    # Mode any
    all_classes = [d['class'] for row in rows for d in row]
    dominant    = Counter(all_classes).most_common(1)[0]
    if dominant[1] == len(all_classes):
        info = VARIANT_CONFIG.get(dominant[0], {})
        return True, f"Semua {len(all_classes)} kardus = {info.get('name','?')}", rows
    mixed  = Counter(all_classes)
    detail = ", ".join(
        f"{VARIANT_CONFIG.get(c,{}).get('name','?')}: {n}"
        for c, n in mixed.items()
    )
    return False, f"Variant tercampur: {detail}", rows

# ============= OVERLAY =============
def draw_overlay(frame, detections, valid, valid_detail, rows, mid_result=None, vote_info=None):
    out  = frame.copy()
    h, w = out.shape[:2]

    # 1. Gambar ROI Deteksi Interaktif (jika aktif atau sedang di-drag)
    if detect_roi_norm is not None:
        rx1, ry1 = int(detect_roi_norm[0] * w), int(detect_roi_norm[1] * h)
        rx2, ry2 = int(detect_roi_norm[2] * w), int(detect_roi_norm[3] * h)
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (0, 220, 220), 2)
        cv2.putText(out, "DETECT ROI [Drag Mouse | X: Clear]", (rx1 + 6, max(148, ry1 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1)
    if roi_drawing and roi_start_pt and roi_curr_pt:
        cv2.rectangle(out, roi_start_pt, roi_curr_pt, (0, 255, 255), 2)

    # 2. Gambar Garis Count Box Statis (tetap penuh, tidak ikut tinggi ROI interaktif)
    if ENABLE_BOX_COUNTER:
        lx = int(COUNT_LINE_X_NORM * w)
        l_color = (0, 255, 0) if count_flash_frames > 0 else (0, 120, 255)
        l_thick = 3 if count_flash_frames > 0 else 2
        cv2.line(out, (lx, 132), (lx, h - 34), l_color, l_thick)
        cv2.putText(out, f"COUNT LINE | Box: {counted_total}", (max(10, lx - 165), 154),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, l_color, 2)

    # Bounding box per deteksi
    for det in detections:
        x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
        cls   = det['class']
        conf  = det['confidence']
        info  = VARIANT_CONFIG.get(cls, {})
        color = info.get('color', (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{info.get('name','?')} {conf:.0%}"
        lsz, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (x1, y1 - lsz[1] - 8), (x1 + lsz[0] + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

    # Garis pemisah baris
    for i, row in enumerate(rows):
        if not row: continue
        ys      = [(d['y1'] + d['y2']) / 2 for d in row]
        row_cy  = int(sum(ys) / len(ys))
        row_cls = Counter([d['class'] for d in row]).most_common(1)[0][0]
        color   = VARIANT_CONFIG.get(row_cls, {}).get('color', (200, 200, 200))
        cv2.line(out, (5, row_cy), (w - 5, row_cy), color, 1)
        cv2.putText(out, f"L{i+1}", (5, row_cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Panel atas
    panel_h = 130
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)

    valid_color = (0, 200, 80) if valid else (60, 60, 255)
    valid_text  = "VALID" if valid else "INVALID"
    cv2.putText(out, valid_text, (w - 160, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, valid_color, 2)
    cv2.rectangle(out, (w - 168, 10), (w - 10, 52), valid_color, 2)

    # Panel Info MID di sisi kanan atas (seperti output terminal)
    if mid_result and mid_result.get('mid'):
        m_status = mid_result.get('status', 'DETECTED')
        m_code   = mid_result.get('mid')
        m_src    = mid_result.get('source') or '-'
        m_name   = mid_result.get('display_name') or '-'
        v_txt    = f" ({vote_info})" if vote_info else ""
        if m_status == "MATCH_VALID":
            m_color = (0, 220, 80)
        elif m_status == "MISMATCH_ALERT":
            m_color = (60, 60, 255)
        else:
            m_color = (0, 220, 255)

        line1 = f"MID: {m_code} [{m_status}]{v_txt}"
        line2 = f"via {m_src}"
        line3 = m_name[:42] + "..." if len(m_name) > 42 else m_name
        cv2.putText(out, line1, (w - 430, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.50, m_color, 2)
        cv2.putText(out, line2, (w - 430, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)
        cv2.putText(out, line3, (w - 430, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.40, m_color, 1)
    else:
        cv2.putText(out, "MID: Mencari...", (w - 430, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 140, 140), 1)

    cv2.putText(out, "PALLET DETECTOR v2 [YOLO26]",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)

    if detections:
        main  = max(detections, key=lambda d: d['confidence'])
        info  = VARIANT_CONFIG.get(main['class'], {})
        color = info.get('color', (255, 255, 255))
        bpl   = info.get('box_per_layer', '?')
        tl    = info.get('total_layers',  '?')
        tb    = info.get('total_boxes',   '?')
        cv2.putText(out,
            f"{info.get('name','?')}  conf={main['confidence']:.0%}  "
            f"| {bpl}box/layer x {tl}layer = {tb}box",
            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    else:
        cv2.putText(out, "Tidak ada deteksi",
                    (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

    detail_short = valid_detail[:80] + "..." if len(valid_detail) > 80 else valid_detail
    cv2.putText(out, detail_short,
                (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 200, 80) if valid else (80, 80, 255), 1)

    active_stats = [f"{VARIANT_CONFIG[k]['name'][:6]}:{variant_counts[k]}" for k in variant_counts if variant_counts[k] > 0]
    stats_detail = " | ".join(active_stats) if active_stats else "Belum ada capture"
    cnt_txt = f"  |  Box Count: {counted_total}" if ENABLE_BOX_COUNTER else ""
    stats = f"Cap: {total_detections}{cnt_txt}  |  {stats_detail}"
    cv2.putText(out, stats,
                (12, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    mode_text = f"Stacking: {STACKING_RULES['mode']}  |  TTA: {'ON' if ENABLE_TTA else 'OFF'}  |  FP16: {'ON' if ENABLE_FP16 else 'OFF'}"
    cv2.putText(out, mode_text,
                (12, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 140, 140), 1)

    # Panel bawah
    cv2.rectangle(out, (0, h - 32), (w, h), (30, 30, 30), -1)
    cv2.putText(out,
        "[SPACE] Capture  [Drag] Set ROI  [X] Clear ROI  [R] Reset  [T] Mode  [A] TTA  [Q] Quit",
        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

    return out

# ============= MAIN =============
print("=" * 60)
print("PALLET VARIANT DETECTOR v2 — YOLO26 EDITION")
print("=" * 60)
print(f"\n  Model      : {MODEL_PATH}")
print(f"  Confidence : {CONFIDENCE_THRESHOLD}")
print(f"  Smoothing  : {SMOOTHING_FRAMES} frames (weighted voting)")
print(f"  TTA        : {'ON' if ENABLE_TTA else 'OFF (toggle [A])'}")
print(f"  FP16       : {'ON' if ENABLE_FP16 else 'OFF'}")
print(f"\n  Variant Config:")
for cid, cfg in VARIANT_CONFIG.items():
    print(f"    [{cid}] {cfg['name']:25s}: "
          f"{cfg['box_per_layer']} box/layer x {cfg['total_layers']} layer "
          f"= {cfg['total_boxes']} box")
print(f"\n  Stacking mode : {STACKING_RULES['mode']}")
if STACKING_RULES['mode'] == 'sequence':
    seq = [VARIANT_CONFIG.get(c, {}).get('name', '?')
           for c in STACKING_RULES['expected_sequence']]
    print(f"  Urutan        : {' -> '.join(seq)} (bawah ke atas)")
    print(f"  (Ubah expected_sequence di STACKING_RULES jika urutan berbeda)")

try:
    model = YOLO(MODEL_PATH)
    print(f"\n  Model loaded OK")
    # Auto-detect GPU untuk FP16
    try:
        import torch
        if not torch.cuda.is_available():
            ENABLE_FP16 = False
            print(f"  GPU tidak tersedia → FP16 disabled")
        else:
            print(f"  GPU: {torch.cuda.get_device_name(0)} → FP16 enabled")
    except ImportError:
        ENABLE_FP16 = False
        print(f"  PyTorch tanpa CUDA → FP16 disabled")
except Exception as e:
    print(f"\n  Gagal load model: {e}")
    exit(1)

print(f"\nOpening camera: {CAMERA_SOURCE}...")


class ThreadedVideoCapture:
    """Membaca frame kamera/RTSP di thread terpisah agar stream tidak terputus atau lag."""
    def __init__(self, src):
        self.src = src
        self.is_rtsp = isinstance(src, str) and ("rtsp" in src or "http" in src)
        self.lock = threading.Lock()
        self.cap = self._open_capture()
        self.ret = False
        self.frame = None
        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _open_capture(self):
        if self.is_rtsp:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            c = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if not c.isOpened():
                c = cv2.VideoCapture(self.src)
            if c.isOpened():
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            c = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
            if not c.isOpened():
                c = cv2.VideoCapture(self.src)
            if c.isOpened():
                c.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                c.set(cv2.CAP_PROP_FPS, 30)
        return c

    def _update(self):
        fail_count = 0
        while self.running:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                    fail_count = 0
                else:
                    fail_count += 1
                    if self.is_rtsp and fail_count >= 30:
                        # Auto-reconnect jika koneksi RTSP terputus sesaat
                        self.cap.release()
                        time.sleep(0.5)
                        self.cap = self._open_capture()
                        fail_count = 0
                    else:
                        time.sleep(0.01)
            else:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


cap = ThreadedVideoCapture(CAMERA_SOURCE)

if not cap.isOpened():
    print(f"  [ERROR] Gagal membuka kamera: {CAMERA_SOURCE}")
    exit(1)

print(f"  Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

class MIDVoteWorker:
    """Worker background untuk auto-read & multi-frame voting MID tanpa bikin lag."""
    def __init__(self, reader, window_size=7, min_interval=0.45):
        self.reader = reader
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.inspect_lock = threading.Lock()
        self.vote_buffer = deque(maxlen=window_size)
        self.pending_task = None
        self.is_busy = False
        self.last_run_time = 0.0
        self.last_zone_seen = time.time()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame, box_roi, expected_variant):
        now = time.time()
        self.last_zone_seen = now
        # Skip box yang terlalu kecil/jauh agar CPU tidak terbebani
        x1, y1, x2, y2 = box_roi
        if (x2 - x1) < 120 or (y2 - y1) < 80:
            return
        with self.lock:
            if self.is_busy or self.pending_task is not None:
                return
            if (now - self.last_run_time) < self.min_interval:
                return
            self.pending_task = (frame.copy(), box_roi, expected_variant)

    def clear_if_idle(self, timeout_sec=1.2):
        if time.time() - self.last_zone_seen > timeout_sec:
            with self.lock:
                if self.vote_buffer:
                    self.vote_buffer.clear()

    def reset(self):
        with self.lock:
            self.vote_buffer.clear()
            self.pending_task = None

    def get_voted_result(self):
        """Ambil MID dengan suara terbanyak dari buffer multi-frame."""
        with self.lock:
            if not self.vote_buffer:
                return None, None
            votes = [item["mid"] for item in self.vote_buffer]
            winner_mid, win_count = Counter(votes).most_common(1)[0]
            total_votes = len(votes)
            # Ambil hasil terbaik untuk MID pemenang (prioritaskan MATCH_VALID)
            matching_items = [item for item in self.vote_buffer if item["mid"] == winner_mid]
            matching_items.sort(
                key=lambda x: (x.get("status") == "MATCH_VALID", x.get("confidence", 0.0)),
                reverse=True
            )
            return matching_items[0], f"{win_count}/{total_votes} votes"

    def _run(self):
        while self.running:
            task = None
            with self.lock:
                if self.pending_task is not None:
                    task = self.pending_task
                    self.pending_task = None
                    self.is_busy = True

            if task is not None:
                frame_c, bx, exp_var = task
                try:
                    with self.inspect_lock:
                        # allow_fallback=False agar tidak jalankan full-box OCR saat background auto-read
                        res = self.reader.inspect(
                            frame_c, box_roi=bx, expected_variant=exp_var, allow_fallback=False
                        )
                    if res and res.get("mid"):
                        with self.lock:
                            self.vote_buffer.append(res)
                except Exception as e:
                    print(f"  [MIDWorker] Error: {e}")
                finally:
                    with self.lock:
                        self.last_run_time = time.time()
                        self.is_busy = False
            else:
                time.sleep(0.03)

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


mid_reader = None
mid_worker = None
if HAS_MID_READER:
    try:
        mid_reader = MIDReader(use_barcode=True, use_ocr=True, ocr_gpu=False)
        if mid_reader.use_ocr:
            mid_reader._init_ocr()  # Pre-load EasyOCR agar capture pertama tidak lag
        if AUTO_MID_READ:
            mid_worker = MIDVoteWorker(mid_reader, window_size=MID_VOTE_WINDOW, min_interval=MID_READ_INTERVAL)
        print("  Pembaca MID Hybrid: Active (Barcode + EasyOCR + Auto-Vote)")
    except Exception as e:
        print(f"  [WARN] Inisialisasi MID Reader gagal: {e}")

print("\n[SPACE] Capture | [R] Reset | [S] Screenshot | [T] Mode | [A] TTA | [Q] Quit\n")
print("=" * 60)

last_detections = []
last_valid      = False
last_detail     = "Menunggu deteksi..."
last_rows       = []
last_mid_result = None
last_mid_votes  = None
last_target_info = None  # (class_id, cx, cy) untuk mendeteksi pergantian box

WINDOW_NAME = 'Pallet Variant Detector v2 [YOLO26]'
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)
cv2.setMouseCallback(WINDOW_NAME, roi_mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.02)
        continue

    fh, fw = frame.shape[:2]
    frame_wh = (fw, fh)
    if count_flash_frames > 0:
        count_flash_frames -= 1

    predict_kwargs = {
        'conf': CONFIDENCE_THRESHOLD,
        'verbose': False,
        'imgsz': 640,
        'augment': ENABLE_TTA
    }
    if ENABLE_FP16:
        predict_kwargs['half'] = True
    # Crop gambar ke area aktif (gabungan DETECT ROI + area COUNT LINE) sebelum masuk YOLO
    # agar resolusi kardus lebih besar/tajam tanpa memutus fungsi COUNT LINE
    inf_x1, inf_y1, inf_x2, inf_y2 = 0, 0, fw, fh
    if detect_roi_norm is not None:
        inf_x1 = max(0, int(detect_roi_norm[0] * fw))
        inf_y1 = max(0, int(detect_roi_norm[1] * fh))
        inf_x2 = min(fw, int(detect_roi_norm[2] * fw))
        inf_y2 = min(fh, int(detect_roi_norm[3] * fh))
        if ENABLE_BOX_COUNTER:
            inf_x1 = min(inf_x1, max(0, int((COUNT_LINE_X_NORM - 0.12) * fw)))
            inf_x2 = max(inf_x2, min(fw, int((COUNT_LINE_X_NORM + 0.12) * fw)))

    infer_img = frame[inf_y1:inf_y2, inf_x1:inf_x2] if (inf_x2 - inf_x1 >= 64 and inf_y2 - inf_y1 >= 64) else frame
    if infer_img is frame:
        inf_x1, inf_y1 = 0, 0

    results = model(infer_img, **predict_kwargs)
    raw_detections = []
    detections = []
    for result in results:
        for box in result.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = bx1 + inf_x1, by1 + inf_y1, bx2 + inf_x1, by2 + inf_y1
            det_item = {
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'confidence': float(box.conf[0]),
                'class':      int(box.cls[0])
            }
            raw_detections.append(det_item)
            # Filter berdasarkan ROI Deteksi Interaktif (jika aktif) untuk variant & MID
            if detect_roi_norm is not None:
                cx_n = ((x1 + x2) / 2.0) / fw
                cy_n = ((y1 + y2) / 2.0) / fh
                if not (detect_roi_norm[0] <= cx_n <= detect_roi_norm[2] and detect_roi_norm[1] <= cy_n <= detect_roi_norm[3]):
                    continue
            detections.append(det_item)

    get_smoothed_detections(detections)

    if box_counter is not None:
        box_counter.update(raw_detections, fw, current_mid_result=last_mid_result)

    active_bx = None
    if detections:
        last_detections = detections
        last_valid, last_detail, last_rows = validate_stacking(detections)

        # Auto-Read MID fleksibel mengikuti box yang terdeteksi
        target_det = max(detections, key=lambda d: d['confidence'])
        active_bx = (int(target_det['x1']), int(target_det['y1']), int(target_det['x2']), int(target_det['y2']))
        cur_cx = (active_bx[0] + active_bx[2]) / 2.0
        cur_cy = (active_bx[1] + active_bx[3]) / 2.0
        cur_cls = target_det['class']

        # Reset voting MID jika box target berganti (beda varian atau posisi loncat ke box lain)
        if last_target_info is not None:
            prev_cls, prev_cx, prev_cy = last_target_info
            if cur_cls != prev_cls or abs(cur_cx - prev_cx) > 150 or abs(cur_cy - prev_cy) > 100:
                last_mid_result = None
                last_mid_votes = None
                if mid_worker is not None:
                    mid_worker.reset()
        last_target_info = (cur_cls, cur_cx, cur_cy)

        if mid_worker is not None:
            exp_name = VARIANT_CONFIG.get(cur_cls, {}).get('name')
            mid_worker.submit(frame, active_bx, exp_name)

            voted_res, vote_str = mid_worker.get_voted_result()
            if voted_res is not None:
                last_mid_result = voted_res
                last_mid_votes = vote_str
            else:
                last_mid_result = None
                last_mid_votes = None
    else:
        # Auto-clear semua kotak bekas jika tidak ada box terdeteksi
        last_detections  = []
        last_valid       = False
        last_detail      = "Menunggu deteksi..."
        last_rows        = []
        last_mid_result  = None
        last_mid_votes   = None
        last_target_info = None
        if mid_worker is not None:
            mid_worker.reset()

    frame_display = draw_overlay(
        frame, last_detections, last_valid, last_detail, last_rows,
        mid_result=last_mid_result, vote_info=last_mid_votes
    )
    if mid_reader and last_mid_result and last_mid_result.get('mid'):
        mid_reader.draw_hud(frame_display, last_mid_result, bbox=active_bx)
    cv2.imshow(WINDOW_NAME, frame_display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        if last_detections:
            # Gunakan weighted voting untuk menentukan kelas dominan
            w_cls, w_conf = get_weighted_dominant_class(last_detections)
            if w_cls is not None:
                cls  = w_cls
                conf = w_conf
            else:
                main = max(last_detections, key=lambda d: d['confidence'])
                cls  = main['class']
                conf = main['confidence']
            total_detections += 1
            variant_counts[cls] = variant_counts.get(cls, 0) + 1
            info = VARIANT_CONFIG.get(cls, {})

            # Jalankan simpan gambar, Excel, dan baca MID (jika belum ada vote) di background thread
            # agar UI window TIDAK nge-freeze/lag saat tombol [SPACE] ditekan
            cap_frame = frame.copy()
            cap_display = frame_display.copy()
            cap_dets = list(last_detections)
            cap_rows_len = len(last_rows)
            cap_valid = last_valid
            cap_detail = last_detail
            cap_total = total_detections
            voted_snapshot = mid_worker.get_voted_result() if mid_worker else (None, None)

            def _async_capture(
                f_raw, f_disp, dets_snap, rows_len, is_val, val_det, tot_cnt,
                v_cls, v_conf, v_info, v_snap
            ):
                mid_code = "-"
                mid_status = "-"
                if mid_reader and dets_snap:
                    try:
                        main_det = max(dets_snap, key=lambda d: d['confidence'])
                        bx = (int(main_det['x1']), int(main_det['y1']), int(main_det['x2']), int(main_det['y2']))
                        voted_res, vote_str = v_snap
                        if voted_res and voted_res.get('mid'):
                            mid_res = voted_res
                            print(f"  MID    : {mid_res.get('mid')} [{mid_res.get('status')}] ({vote_str}, via {mid_res.get('source')})")
                        else:
                            if mid_worker:
                                with mid_worker.inspect_lock:
                                    mid_res = mid_reader.inspect(
                                        f_raw, box_roi=bx, expected_variant=v_info.get('name'), allow_fallback=False
                                    )
                            else:
                                mid_res = mid_reader.inspect(
                                    f_raw, box_roi=bx, expected_variant=v_info.get('name'), allow_fallback=False
                                )
                            if mid_res.get('mid'):
                                print(f"  MID    : {mid_res.get('mid')} [{mid_res.get('status')}] via {mid_res.get('source')}")
                            else:
                                print("  MID    : Tidak terbaca pada crop")

                        if mid_res.get('mid'):
                            mid_code = mid_res.get('mid')
                            mid_status = mid_res.get('status')
                        mid_reader.draw_hud(f_disp, mid_res, bbox=bx)
                    except Exception as e:
                        print(f"  MID read error: {e}")

                log_to_excel(v_cls, v_conf, is_val, val_det,
                             notes=f"{len(dets_snap)} det, {rows_len} baris, weighted",
                             mid_code=mid_code, mid_status=mid_status)

                ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
                spath = os.path.join(OUTPUT_PATH, f"detection_{ts}.jpg")
                cv2.imwrite(spath, f_disp)

                valid_str = "VALID" if is_val else "INVALID"
                print(f"\n  CAPTURED -> {v_info.get('name','?')}  conf={v_conf:.0%}  "
                      f"status={valid_str}  total={tot_cnt}  [weighted]")
                if mid_code != "-":
                    print(f"  MID    : {mid_code} ({mid_status})")
                print(f"  Detail : {val_det}")
                print(f"  Pallet : {v_info.get('box_per_layer','?')} box/layer x "
                      f"{v_info.get('total_layers','?')} layer = "
                      f"{v_info.get('total_boxes','?')} box")

            threading.Thread(
                target=_async_capture,
                args=(
                    cap_frame, cap_display, cap_dets, cap_rows_len, cap_valid,
                    cap_detail, cap_total, cls, conf, info, voted_snapshot
                ),
                daemon=True
            ).start()
        else:
            print("\n  Tidak ada deteksi!")

    elif key in (ord('x'), ord('X')):
        detect_roi_norm = None
        save_roi_config()
        print("\n  [ROI] Detect ROI dihapus (Full Frame aktif)")

    elif key in (ord('r'), ord('R')):
        total_detections    = 0
        counted_total       = 0
        variant_counts      = {i: 0 for i in range(len(VARIANT_CONFIG))}
        counted_per_variant = {i: 0 for i in range(len(VARIANT_CONFIG))}
        detection_buffer.clear()
        last_detections     = []
        last_valid          = False
        last_detail         = "Menunggu deteksi..."
        last_rows           = []
        last_mid_result     = None
        last_mid_votes      = None
        last_target_info    = None
        if box_counter:
            box_counter.reset()
        if mid_worker:
            mid_worker.reset()
        print("\n  Statistik & Box Counter di-reset")

    elif key in (ord('s'), ord('S')):
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        spath = os.path.join(OUTPUT_PATH, f"screenshot_{ts}.jpg")
        cv2.imwrite(spath, frame_display)
        print(f"\n  Screenshot: {spath}")

    elif key in (ord('t'), ord('T')):
        STACKING_RULES['mode'] = ('any' if STACKING_RULES['mode'] == 'sequence'
                                  else 'sequence')
        print(f"\n  Stacking mode -> {STACKING_RULES['mode']}")

    elif key in (ord('a'), ord('A')):
        ENABLE_TTA = not ENABLE_TTA
        print(f"\n  TTA (Test-Time Augmentation) -> {'ON' if ENABLE_TTA else 'OFF'}")
        if ENABLE_TTA:
            print("  TTA meningkatkan akurasi tapi sedikit lebih lambat.")

    elif key in (ord('q'), ord('Q')):
        break

if mid_worker:
    mid_worker.stop()
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*60)
print("DETECTION SUMMARY")
print("="*60)
print(f"Total Captures : {total_detections}")
for cid, cnt in variant_counts.items():
    if cnt > 0:
        info = VARIANT_CONFIG.get(cid, {})
        pct  = cnt / total_detections * 100 if total_detections > 0 else 0
        print(f"  {info.get('name', f'Class {cid}'):25s}: {cnt} ({pct:.1f}%)")
print(f"\nLog Excel : {excel_file}")
print("="*60)