# -*- coding: utf-8 -*-
"""
Pallet Dataset Collection System - v2.5 MULTI-BOUNDING-BOX & MIXED-CLASS EDITION
Fitur Utama:
  - Fleksibel Multi-Bounding Box: Bisa membuat 1 atau BANYAK bounding box dalam 1 frame gambar.
  - Multi-Class (Campur Varian): Tiap bounding box bisa memiliki kelas variannya masing-masing.
  - Interaktif Mouse Drawing: Drag mouse (klik kiri) untuk menambahkan box dengan varian aktif.
  - Hapus/Undo Praktis: Klik kanan pada box atau tekan [BACKSPACE] untuk membatalkan box terakhir.
  - Visual Color Tagging: Tiap box diberi nomor (#1, #2, dst.) dan warna sesuai kelas variannya.
  - Auto-Grouping:
      * Jika semua box memiliki varian sama -> disimpan ke folder variant_{VARIANT}
      * Jika box berisi varian campuran      -> disimpan ke folder variant_MIXED
      * Jika tanpa box / background          -> disimpan ke folder variant_NEGATIVE
  - Otomatis Export YOLO Labels (multi-line) & Train/Val Split (80/20) dengan data.yaml akurat.

By: Yaser Ali Husen / Antigravity AI (Multi-Box & Mixed-Class Upgrade)
"""

import cv2
import numpy as np
from datetime import datetime
import os
import json
import shutil
import sys
from collections import Counter

# ============= DIREKTORI PROYEK =============
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "dataset"))
IMAGES_DIR   = os.path.join(DATASET_ROOT, "images")
LABELS_DIR   = os.path.join(DATASET_ROOT, "labels")
METADATA_FILE = os.path.join(DATASET_ROOT, "dataset_metadata.json")

# ============= CONFIGURATION 10 VARIAN + NEGATIVE + MIXED =============
VARIANT_CONFIG = {
    'SACHET_20GR': {
        'name':          'Sachet 20gr Lunch Box',
        'class_id':      0,
        'color':         (0, 200, 80),      # Hijau cerah
        'box_per_layer': 14,
        'total_layers':  6,
        'total_boxes':   14 * 6,            # 84 box per pallet
    },
    'YB_77': {
        'name':          'Variant YB 77',
        'class_id':      1,
        'color':         (0, 165, 255),     # Oranye-kuning
        'box_per_layer': 20,
        'total_layers':  6,
        'total_boxes':   20 * 6,            # 120 box per pallet
    },
    'BB_725': {
        'name':          'Variant BB 725',
        'class_id':      2,
        'color':         (80, 80, 255),     # Merah muda keunguan
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   13 * 7,            # 91 box per pallet
    },
    'YB_P_700_G': {
        'name':          'Variant YB P 700 G',
        'class_id':      3,
        'color':         (0, 220, 0),       # Hijau daun
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   13 * 7,            # 91 box per pallet
    },
    'BB_P_270G_H': {
        'name':          'Variant BB P 270G H',
        'class_id':      4,
        'color':         (255, 120, 0),     # Biru muda
        'box_per_layer': 11,
        'total_layers':  7,
        'total_boxes':   11 * 7,            # 77 box per pallet
    },
    'YB_P_700G_NONPROMO': {
        'name':          'Variant YB P 700G NON PROMO',
        'class_id':      5,
        'color':         (0, 0, 255),       # Merah
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   13 * 7,            # 91 box per pallet
    },
    'YB_P_550G_H': {
        'name':          'Variant YB P 550G H',
        'class_id':      6,
        'color':         (180, 50, 0),      # Biru Tua
        'box_per_layer': 13,
        'total_layers':  7,
        'total_boxes':   13 * 7,            # 91 box per pallet
    },
    'YB_P_250_G': {
        'name':          'Variant YB P 250 G',
        'class_id':      7,
        'color':         (0, 140, 255),     # Oranye
        'box_per_layer': 11,
        'total_layers':  8,
        'total_boxes':   11 * 8,            # 88 box per pallet
    },
    'BB_P_77G_H_N': {
        'name':          'Variant BB P 77G H N',
        'class_id':      8,
        'color':         (200, 50, 180),    # Ungu
        'box_per_layer': 20,
        'total_layers':  6,
        'total_boxes':   20 * 6,            # 120 box per pallet
    },
    'YB_P_1000G': {
        'name':          'Variant YB P 1000G',
        'class_id':      9,
        'color':         (180, 105, 255),   # Pink
        'box_per_layer': 11,
        'total_layers':  5,
        'total_boxes':   11 * 5,            # 55 box per pallet
    },
    'NEGATIVE': {
        'name':          'No Box (Background)',
        'class_id':      -1,
        'color':         (128, 128, 128),   # Abu-abu
        'box_per_layer': 0,
        'total_layers':  0,
        'total_boxes':   0,
    },
    'MIXED': {
        'name':          'Mixed Variants (Multi-Class)',
        'class_id':      -2,
        'color':         (255, 255, 0),     # Cyan / Kuning cerah
        'box_per_layer': 0,
        'total_layers':  0,
        'total_boxes':   0,
    }
}

# Kamera Source (0 = default webcam, 1 = external usb, atau rtsp string)
CAMERA_SOURCE = "rtsp://admin:1q2w3e4r@10.11.9.128:554/Streaming/Channels/101"

ALL_VARIANTS = list(VARIANT_CONFIG.keys())

for variant in ALL_VARIANTS:
    os.makedirs(os.path.join(IMAGES_DIR, f"variant_{variant}"), exist_ok=True)
    os.makedirs(os.path.join(LABELS_DIR, f"variant_{variant}"), exist_ok=True)

CURRENT_VARIANT = 'SACHET_20GR'

CAPTURE_MODES = {
    'center':          'Center View - Normal',
    'close':           'Close Up - Dekat',
    'far':             'Far View - Jauh',
    'angle_left':      'Angle Left - Dari Kiri',
    'angle_right':     'Angle Right - Dari Kanan',
    'angle_top':       'Top View - Dari Atas',
    'with_background': 'With Background - Ada Orang/Objek',
    'low_light':       'Low Light - Cahaya Gelap',
    'high_light':      'High Light - Cahaya Terang'
}
CURRENT_MODE = 'center'

# ============= STATE MULTI-BOUNDING-BOX =============
# boxes_list berisi: [{'rect': (x1, y1, x2, y2), 'variant': 'YB_77', 'class_id': 1, 'color': (..), 'name': '..'}, ...]
boxes_list = []
drawing = False
roi_start = None
current_drawing_rect = None

dataset_stats = {
    v: {'total': 0, 'modes': {m: 0 for m in CAPTURE_MODES}} if v not in ('NEGATIVE', 'MIXED') else {'total': 0, 'modes': {}}
    for v in ALL_VARIANTS
}
dataset_stats['total'] = 0

# Muat metadata jika ada
metadata = {
    'created':  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    'variants': {
        k: {
            'name':          v['name'],
            'class_id':      v['class_id'],
            'box_per_layer': v['box_per_layer'],
            'total_layers':  v['total_layers'],
            'total_boxes':   v['total_boxes'],
        }
        for k, v in VARIANT_CONFIG.items() if k not in ('NEGATIVE', 'MIXED')
    },
    'stats':    dataset_stats,
    'captures': []
}

if os.path.exists(METADATA_FILE):
    try:
        with open(METADATA_FILE, 'r') as f:
            loaded_meta = json.load(f)
            metadata['captures'] = loaded_meta.get('captures', [])
    except Exception as e:
        print(f"[WARN] Gagal memuat metadata lama: {e}")

def save_metadata():
    metadata['stats'] = dataset_stats
    metadata['last_updated'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)

def sync_dataset_stats_from_disk():
    """Sinkronisasi jumlah gambar langsung dari file fisik di folder images."""
    total = 0
    for v in ALL_VARIANTS:
        v_dir = os.path.join(IMAGES_DIR, f"variant_{v}")
        if os.path.exists(v_dir):
            cnt = len([f for f in os.listdir(v_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        else:
            cnt = 0
        if v not in dataset_stats:
            dataset_stats[v] = {'total': 0, 'modes': {m: 0 for m in CAPTURE_MODES}} if v not in ('NEGATIVE', 'MIXED') else {'total': 0, 'modes': {}}
        dataset_stats[v]['total'] = cnt
        total += cnt
    dataset_stats['total'] = total
    save_metadata()

sync_dataset_stats_from_disk()

# ============= YOLO MULTI-BOX LABEL GENERATOR =============
def create_yolo_label_from_boxes(boxes, image_width, image_height):
    """
    Membuat string label format YOLOv8 (multi-line) dari daftar kotak.
    Setiap baris: <class_id> <cx> <cy> <w> <h> dalam rentang normalized [0..1]
    """
    lines = []
    for b in boxes:
        class_id = b.get('class_id')
        if class_id is None or class_id < 0:
            continue

        x1, y1, x2, y2 = b['rect']
        x1 = max(0, min(x1, image_width  - 1))
        x2 = max(0, min(x2, image_width  - 1))
        y1 = max(0, min(y1, image_height - 1))
        y2 = max(0, min(y2, image_height - 1))

        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1

        cx = (x1 + x2) / 2.0 / float(image_width)
        cy = (y1 + y2) / 2.0 / float(image_height)
        w  = (x2 - x1) / float(image_width)
        h  = (y2 - y1) / float(image_height)

        if w > 0.005 and h > 0.005:
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return "\n".join(lines) + ("\n" if lines else "")

# ============= AUTO BOX DETECTION (CONTOURS) =============
def auto_detect_boxes(frame):
    """Mendeteksi kontur semua kardus potensial di frame."""
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges   = cv2.Canny(blurred, 30, 100)
    kernel  = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return []

    h, w = frame.shape[:2]
    frame_area = w * h
    detected_boxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.015:  # minimal 1.5% area layar
            continue
        if area > frame_area * 0.95:  # bukan layar penuh
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 8
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        detected_boxes.append((x1, y1, x2, y2))

    return detected_boxes

# ============= MOUSE CALLBACK MULTI-BOUNDING-BOX =============
def mouse_callback(event, x, y, flags, param):
    global drawing, roi_start, current_drawing_rect, boxes_list, CURRENT_VARIANT

    # 1. KLIK KIRI: Mulai gambar box
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        roi_start = (x, y)
        current_drawing_rect = None

    # 2. MOUSE MOVE: Update kotak preview
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing and roi_start is not None:
            current_drawing_rect = (roi_start[0], roi_start[1], x, y)

    # 3. LEPAS KLIK KIRI: Tambahkan kotak baru ke daftar
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing and roi_start is not None:
            drawing = False
            x1, y1 = roi_start
            x2, y2 = x, y
            rx1, rx2 = min(x1, x2), max(x1, x2)
            ry1, ry2 = min(y1, y2), max(y1, y2)

            # Validasi ukuran minimal box (minimal 20x20 pixel)
            if (rx2 - rx1) >= 20 and (ry2 - ry1) >= 20:
                cfg = VARIANT_CONFIG[CURRENT_VARIANT]
                new_box = {
                    'rect':     (rx1, ry1, rx2, ry2),
                    'variant':  CURRENT_VARIANT,
                    'class_id': cfg['class_id'],
                    'color':    cfg['color'],
                    'name':     cfg['name']
                }
                boxes_list.append(new_box)
                print(f"  [+BOX #{len(boxes_list)}] {CURRENT_VARIANT} ({rx2-rx1}x{ry2-ry1} px) ditambahkan!")
            else:
                print("  [INFO] Kotak terlalu kecil, diabaikan.")

            current_drawing_rect = None

    # 4. KLIK KANAN: Hapus box yang diklik (atau undo box terakhir jika klik di luar)
    elif event == cv2.EVENT_RBUTTONDOWN:
        if not boxes_list:
            return
        
        # Cari box mana yang melingkupi titik klik mouse
        removed_idx = None
        for idx in reversed(range(len(boxes_list))):
            bx1, by1, bx2, by2 = boxes_list[idx]['rect']
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                removed_idx = idx
                break

        if removed_idx is not None:
            removed = boxes_list.pop(removed_idx)
            print(f"  [-BOX #{removed_idx + 1}] {removed['variant']} berhasil dihapus!")
        else:
            # Jika klik kanan di luar semua box, hapus box terakhir (undo)
            removed = boxes_list.pop()
            print(f"  [UNDO] Box #{len(boxes_list) + 1} ({removed['variant']}) dihapus!")

# ============= VISUALISASI FRAME OVERLAY =============
def draw_frame_overlay(frame, active_variant, mode, boxes, current_rect):
    out  = frame.copy()
    h, w = out.shape[:2]
    active_cfg = VARIANT_CONFIG[active_variant]

    # 1. Gambar Semua Bounding Box yang Sudah Ada
    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = b['rect']
        color = b['color']
        var_name = b['variant']
        label = f"#{idx + 1}: {var_name}"

        # Gambar rectangle box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Label tag di atas box (font lebih jelas)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        tag_y1 = max(95, y1 - th - baseline - 8)
        tag_y2 = max(95 + th + baseline + 8, y1)
        tag_x2 = min(w, x1 + tw + 10)
        cv2.rectangle(out, (x1, tag_y1), (tag_x2, tag_y2), color, -1)
        cv2.putText(out, label, (x1 + 5, tag_y2 - baseline - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2, cv2.LINE_AA)

    # 2. Gambar Box yang Sedang Di-drag
    if current_rect is not None:
        cx1, cy1, cx2, cy2 = current_rect
        rx1, rx2 = min(cx1, cx2), max(cx1, cx2)
        ry1, ry2 = min(cy1, cy2), max(cy1, cy2)
        drag_color = active_cfg['color']
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), drag_color, 2)
        drag_label = f"+#{len(boxes) + 1}: {active_variant}"
        cv2.putText(out, drag_label, (rx1 + 5, max(115, ry1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, drag_color, 2, cv2.LINE_AA)

    # 3. Header Bar Atas (Tinggi 95px - Font Lebih Besar & Mudah Dibaca)
    cv2.rectangle(out, (0, 0), (w, 95), (15, 15, 15), -1)
    cv2.line(out, (0, 95), (w, 95), (0, 200, 255), 2)

    # Baris 1: Varian Aktif
    cv2.putText(out, "VARIAN AKTIF :", (15, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(out, f"[{active_variant}]  -  {active_cfg['name']}", (195, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.70, active_cfg['color'], 2, cv2.LINE_AA)

    # Mode Kamera di kanan atas
    mode_text = f"Mode: {mode.upper()}"
    (mw, _), _ = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(out, mode_text, (w - mw - 20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Baris 2: Ringkasan Box di Frame Saat Ini
    if boxes:
        class_counter = Counter([b['variant'] for b in boxes])
        breakdown_str = ", ".join(f"{count}x {name}" for name, count in class_counter.items())
        box_status_text = f"TOTAL BOX: {len(boxes)} BOX ({breakdown_str})  -->  [SIAP CAPTURE - SPACE]"
        status_color = (0, 255, 120)
    else:
        if active_variant == 'NEGATIVE':
            box_status_text = "Mode Negative (Background) --> Tekan [SPACE] untuk simpan tanpa box"
            status_color = (180, 180, 180)
        else:
            box_status_text = "Belum ada box --> Silakan DRAG MOUSE (Klik Kiri) untuk membuat kotak kardus"
            status_color = (100, 220, 255)

    cv2.putText(out, box_status_text, (15, 58),
                cv2.FONT_HERSHEY_DUPLEX, 0.58, status_color, 2, cv2.LINE_AA)

    # Baris 3: Total Dataset Info & Keterangan Box Persistent
    cur_cnt = dataset_stats.get(active_variant, {}).get('total', 0)
    dataset_info = f"Koleksi [{active_variant}]: {cur_cnt} foto  |  Total Dataset: {dataset_stats['total']} foto  |  *Kotak tetap tersimpan setelah capture (Tekan [C] untuk reset)"
    cv2.putText(out, dataset_info, (15, 83),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 190), 1, cv2.LINE_AA)

    # 4. Hint Bar Bawah (Tinggi 34px)
    cv2.rectangle(out, (0, h - 34), (w, h), (25, 25, 25), -1)
    cv2.line(out, (0, h - 34), (w, h - 34), (60, 60, 60), 1)
    hint = "[DRAG MOUSE] Tambah Box   [KLIK KANAN / BKSP] Hapus   [SPACE] Capture   [C] Reset Semua Box   [Q] Keluar"
    cv2.putText(out, hint, (15, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    return out

# ============= CAPTURE DATASET (MULTI-BOX & MIXED-CLASS) =============
def capture_dataset_image(frame, boxes, mode, active_variant):
    """
    Menyimpan citra dan label YOLOv8 multi-bounding box.
    Otomatis mengelompokkan:
      - 0 box / NEGATIVE -> variant_NEGATIVE
      - 1 kelas yang sama -> variant_{variant}
      - Campuran varian  -> variant_MIXED
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    height, width = frame.shape[:2]

    # Tentukan kategori folder penyimpanan
    if not boxes:
        folder_category = 'NEGATIVE'
    else:
        unique_variants = list(set([b['variant'] for b in boxes]))
        if len(unique_variants) == 1:
            folder_category = unique_variants[0]
        else:
            folder_category = 'MIXED'

    filename = f"{folder_category}_{mode}_{timestamp}"
    img_path = os.path.join(IMAGES_DIR, f"variant_{folder_category}", f"{filename}.jpg")
    label_path = os.path.join(LABELS_DIR, f"variant_{folder_category}", f"{filename}.txt")

    # 1. Simpan Gambar
    cv2.imwrite(img_path, frame)

    # 2. Simpan Label YOLO
    label_str = create_yolo_label_from_boxes(boxes, width, height)
    with open(label_path, 'w', encoding='utf-8') as f:
        f.write(label_str)

    # 3. Update Statistik
    if folder_category not in dataset_stats:
        dataset_stats[folder_category] = {'total': 0, 'modes': {}}
    dataset_stats[folder_category]['total'] += 1
    if folder_category not in ('NEGATIVE', 'MIXED'):
        if 'modes' not in dataset_stats[folder_category]:
            dataset_stats[folder_category]['modes'] = {}
        dataset_stats[folder_category]['modes'][mode] = dataset_stats[folder_category]['modes'].get(mode, 0) + 1
    dataset_stats['total'] = dataset_stats.get('total', 0) + 1

    # 4. Catat Metadata
    box_records = [
        {
            'variant':  b['variant'],
            'class_id': b['class_id'],
            'rect':     list(b['rect'])
        }
        for b in boxes
    ]
    metadata['captures'].append({
        'timestamp':       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'folder_category': folder_category,
        'mode':            mode,
        'filename':        filename,
        'image_path':      img_path,
        'label_path':      label_path,
        'image_size':      {'width': width, 'height': height},
        'boxes':           box_records,
        'total_boxes':     len(boxes)
    })
    save_metadata()

    return filename, folder_category

# ============= GENERATE TRAIN / VAL SPLIT =============
def generate_train_val_split(train_ratio=0.8):
    print("\n" + "=" * 60)
    print(f"GENERATING TRAIN/VAL SPLIT ({int(train_ratio*100)}/{int((1-train_ratio)*100)})")
    print("=" * 60)

    for split in ['train', 'val']:
        os.makedirs(os.path.join(DATASET_ROOT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(DATASET_ROOT, split, 'labels'), exist_ok=True)

    split_stats = {'train': {}, 'val': {}}

    for variant in ALL_VARIANTS:
        img_dir = os.path.join(IMAGES_DIR, f"variant_{variant}")
        lbl_dir = os.path.join(LABELS_DIR, f"variant_{variant}")

        if not os.path.exists(img_dir):
            continue

        images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not images:
            continue

        np.random.shuffle(images)
        n_train = max(1, int(len(images) * train_ratio))
        splits  = {'train': images[:n_train], 'val': images[n_train:]}

        for split, imgs in splits.items():
            split_stats[split][variant] = len(imgs)
            for img_name in imgs:
                base = os.path.splitext(img_name)[0]
                shutil.copy(os.path.join(img_dir, img_name),
                            os.path.join(DATASET_ROOT, split, 'images', img_name))
                src_lbl = os.path.join(lbl_dir, f"{base}.txt")
                if os.path.exists(src_lbl):
                    shutil.copy(src_lbl,
                                os.path.join(DATASET_ROOT, split, 'labels', f"{base}.txt"))

    # Daftar nama kelas terurut sesuai class_id 0..9 (tanpa NEGATIVE dan MIXED)
    ordered_classes = sorted(
        [(v['class_id'], v['name'].replace(' ', '_'))
         for k, v in VARIANT_CONFIG.items() if k not in ('NEGATIVE', 'MIXED')],
        key=lambda x: x[0]
    )
    class_names = [c[1] for c in ordered_classes]

    pallet_comments = []
    for k, v in VARIANT_CONFIG.items():
        if k in ('NEGATIVE', 'MIXED'): continue
        pallet_comments.append(
            f"# [{v['class_id']}] {v['name']} : {v['box_per_layer']} box/layer x {v['total_layers']} layer = {v['total_boxes']} box"
        )
    pallet_comment_str = "\n".join(pallet_comments)

    yaml_content = f"""# Pallet Variant Detection Dataset - v2.5 Multi-Box Labels
path: {DATASET_ROOT}
train: train/images
val:   val/images

nc: {len(class_names)}
names: {class_names}

# Pallet configuration:
{pallet_comment_str}

created: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    yaml_path = os.path.join(DATASET_ROOT, "data.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"\nHasil Train/Val Split:")
    for split in ['train', 'val']:
        total = sum(split_stats[split].values())
        print(f"\n  {split.upper()}:")
        for v in ALL_VARIANTS:
            c = split_stats[split].get(v, 0)
            if c > 0:
                print(f"    {v:22s}: {c} images")
        print(f"    Total {split.upper()}   : {total} images")
    print(f"\n  data.yaml berhasil diperbarui: {yaml_path}")
    print("=" * 60)

# ============= HAPUS CAPTURE TERAKHIR =============
def delete_last_capture():
    if not metadata['captures']:
        print("  [DELETE] Tidak ada capture dalam sesi ini untuk dihapus.")
        return False
    last = metadata['captures'][-1]
    folder_cat = last.get('folder_category', last.get('variant', 'MIXED'))
    mode = last.get('mode', 'center')
    try:
        if os.path.exists(last['image_path']):
            os.remove(last['image_path'])
        if os.path.exists(last['label_path']):
            os.remove(last['label_path'])
        if folder_cat in dataset_stats:
            dataset_stats[folder_cat]['total'] = max(0, dataset_stats[folder_cat]['total'] - 1)
            if folder_cat not in ('NEGATIVE', 'MIXED') and 'modes' in dataset_stats[folder_cat]:
                dataset_stats[folder_cat]['modes'][mode] = max(0, dataset_stats[folder_cat]['modes'].get(mode, 0) - 1)
        dataset_stats['total'] = max(0, dataset_stats.get('total', 0) - 1)
        metadata['captures'].pop()
        save_metadata()
        print(f"  [DELETE] Berhasil menghapus: {last['filename']}")
        return True
    except Exception as e:
        print(f"  [ERROR] Gagal menghapus file: {e}")
        return False

# ============= VALIDASI LABEL =============
def validate_existing_labels():
    print("\n" + "=" * 60)
    print("VALIDASI LABEL DATASET")
    print("=" * 60)
    total_files = 0
    total_boxes_found = 0
    multi_box_files = 0

    for variant in ALL_VARIANTS:
        lbl_dir = os.path.join(LABELS_DIR, f"variant_{variant}")
        if not os.path.exists(lbl_dir):
            continue
        for fname in os.listdir(lbl_dir):
            if not fname.endswith('.txt'):
                continue
            total_files += 1
            fpath = os.path.join(lbl_dir, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            box_count = len(lines)
            total_boxes_found += box_count
            if box_count > 1:
                multi_box_files += 1

    print(f"  Total Label Files  : {total_files}")
    print(f"  Total Bounding Box : {total_boxes_found}")
    print(f"  File Multi-Box     : {multi_box_files}")
    print(f"  Rata-rata Box/Foto : {total_boxes_found / max(1, total_files):.2f}")
    print("=" * 60)

# ============= PROGRAM UTAMA (MAIN) =============
def main():
    global CURRENT_VARIANT, CURRENT_MODE, boxes_list, drawing, roi_start, current_drawing_rect

    print("=" * 65)
    print("   PALLET DATASET COLLECTOR v2.5 - MULTI-BOX & MIXED-CLASS   ")
    print("=" * 65)
    print(f"Dataset Root: {DATASET_ROOT}")
    sync_dataset_stats_from_disk()
    print(f"Total Dataset Saat Ini: {dataset_stats['total']} foto terdaftar\n")

    print("─── PINTASAN TOMBOL VARIAN KELAS ──────────────────────")
    print("  [S] Sachet 20gr        [Y] YB 77            [B] BB 725")
    print("  [Z] YB P 700 G         [X] BB P 270G H      [P] YB 700G NONPROMO")
    print("  [H] YB P 550G H        [O] YB P 250 G       [U] BB P 77G H N")
    print("  [K] YB P 1000G         [N] Negative (No Box)")
    print("───────────────────────────────────────────────────────")
    print("─── CARA KERJA MULTI-BOUNDING-BOX ─────────────────────")
    print("  1. Pilih Varian yang diinginkan (misal tekan [Z] atau [B])")
    print("  2. Drag Mouse (klik kiri) di layar -> Kotak kardus ditambahkan!")
    print("  3. Anda bisa ganti varian lain (misal tekan [Y]), lalu drag lagi.")
    print("  4. Kotak salah? Klik KANAN pada kotak atau tekan [BACKSPACE] untuk hapus.")
    print("  5. Tekan [SPACE] untuk Capture dan simpan semua kotak sekaligus!")
    print("───────────────────────────────────────────────────────")

    # Buka Kamera
    print("\nMembuka kamera...")
    is_rtsp = isinstance(CAMERA_SOURCE, str) and ("rtsp" in CAMERA_SOURCE or "http" in CAMERA_SOURCE)
    if is_rtsp:
        cap = cv2.VideoCapture(CAMERA_SOURCE)
    else:
        cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
        if not cap.isOpened():
            fallback_source = 1 if CAMERA_SOURCE == 0 else 0
            cap = cv2.VideoCapture(fallback_source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_SOURCE)

    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka kamera pada index {CAMERA_SOURCE}! Pastikan webcam terhubung.")
        return

    if not is_rtsp:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if not is_rtsp else 1920
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if not is_rtsp else 1080
    print(f"✓ Kamera Siap: {actual_w}x{actual_h} px\n")

    window_name = 'Pallet Dataset Collector v2.5 (Multi-Box)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.setMouseCallback(window_name, mouse_callback)

    variant_keys = {
        ord('s'): 'SACHET_20GR',         ord('S'): 'SACHET_20GR',
        ord('y'): 'YB_77',               ord('Y'): 'YB_77',
        ord('b'): 'BB_725',              ord('B'): 'BB_725',
        ord('z'): 'YB_P_700_G',          ord('Z'): 'YB_P_700_G',
        ord('x'): 'BB_P_270G_H',         ord('X'): 'BB_P_270G_H',
        ord('p'): 'YB_P_700G_NONPROMO',  ord('P'): 'YB_P_700G_NONPROMO',
        ord('h'): 'YB_P_550G_H',         ord('H'): 'YB_P_550G_H',
        ord('o'): 'YB_P_250_G',          ord('O'): 'YB_P_250_G',
        ord('u'): 'BB_P_77G_H_N',        ord('U'): 'BB_P_77G_H_N',
        ord('k'): 'YB_P_1000G',          ord('K'): 'YB_P_1000G',
        ord('n'): 'NEGATIVE',            ord('N'): 'NEGATIVE',
    }

    mode_keys = {
        ord('1'): 'center',          ord('2'): 'close',
        ord('3'): 'far',             ord('4'): 'angle_left',
        ord('5'): 'angle_right',     ord('6'): 'angle_top',
        ord('7'): 'with_background', ord('8'): 'low_light',
        ord('9'): 'high_light'
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Render overlay interaktif
            frame_display = draw_frame_overlay(
                frame, CURRENT_VARIANT, CURRENT_MODE, boxes_list, current_drawing_rect)
            cv2.imshow(window_name, frame_display)

            key = cv2.waitKey(1) & 0xFF

            # ── 1. CAPTURE [SPACE] ──
            if key == ord(' '):
                if not boxes_list and CURRENT_VARIANT != 'NEGATIVE':
                    print("[CAPTURE] x Belum ada bounding box! Silakan DRAG MOUSE untuk membuat kotak kardus.")
                    print("            (Atau pilih [N] jika ingin menyimpan foto Background / No Pallet)")
                    continue

                fn, cat = capture_dataset_image(frame, boxes_list, CURRENT_MODE, CURRENT_VARIANT)
                count_str = f"{len(boxes_list)} box" if boxes_list else "0 box (Negative)"
                print(f"[CAPTURE] Berhasil disimpan! Kategori: variant_{cat} | Jumlah: {count_str} | File: {fn}.jpg")
                print("          -> Bounding box dipertahankan untuk capture berikutnya. Tekan [C] jika ingin reset kotak.")

            # ── 2. UNDO LAST BOX [BACKSPACE], [CTRL+Z], [-] ──
            elif key in (8, 26, ord('-')):
                if boxes_list:
                    removed = boxes_list.pop()
                    print(f"  [UNDO] Box #{len(boxes_list) + 1} ({removed['variant']}) dihapus!")
                else:
                    print("  [UNDO] Tidak ada kotak untuk dihapus.")

            # ── 3. CLEAR ALL BOXES [C] ──
            elif key in (ord('c'), ord('C')):
                boxes_list.clear()
                print("  [CLEAR] Semua bounding box di-reset!")

            # ── 4. AUTO-DETECT CONTOURS [A] ──
            elif key in (ord('a'), ord('A')):
                auto_boxes = auto_detect_boxes(frame)
                if auto_boxes:
                    cfg = VARIANT_CONFIG[CURRENT_VARIANT]
                    added_count = 0
                    for rect in auto_boxes:
                        boxes_list.append({
                            'rect':     rect,
                            'variant':  CURRENT_VARIANT,
                            'class_id': cfg['class_id'],
                            'color':    cfg['color'],
                            'name':     cfg['name']
                        })
                        added_count += 1
                    print(f"  [AUTO] Menambahkan {added_count} kotak otomatis sebagai {CURRENT_VARIANT}!")
                else:
                    print("  [AUTO] Tidak ada objek kardus terdeteksi.")

            # ── 5. GANTI KELAS VARIAN ──
            elif key in variant_keys:
                CURRENT_VARIANT = variant_keys[key]
                v_name = VARIANT_CONFIG[CURRENT_VARIANT]['name']
                print(f"[VARIAN AKTIF] -> {CURRENT_VARIANT} ({v_name})")

            # ── 6. GANTI CAPTURE MODE [1-9] ──
            elif key in mode_keys:
                CURRENT_MODE = mode_keys[key]
                print(f"[MODE] -> {CAPTURE_MODES[CURRENT_MODE]}")

            # ── 7. GENERATE TRAIN / VAL SPLIT [G] ──
            elif key in (ord('g'), ord('G')):
                cap.release()
                cv2.destroyAllWindows()
                generate_train_val_split()
                # Buka kembali kamera
                if is_rtsp:
                    cap = cv2.VideoCapture(CAMERA_SOURCE)
                else:
                    cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(window_name, mouse_callback)
                print("Kamera kembali aktif.\n")

            # ── 8. DELETE LAST CAPTURE [D] ──
            elif key in (ord('d'), ord('D')):
                delete_last_capture()

            # ── 9. VALIDASI LABEL [V] ──
            elif key in (ord('v'), ord('V')):
                validate_existing_labels()

            # ── 10. QUIT [Q] ──
            elif key in (ord('q'), ord('Q'), 27):
                print("[INFO] Program dihentikan.")
                break

    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan via keyboard interrupt.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print("RINGKASAN DATASET TERAKHIR")
        print("=" * 60)
        for var in ALL_VARIANTS:
            cnt = dataset_stats.get(var, {}).get('total', 0)
            if cnt > 0:
                print(f"  variant_{var:20s}: {cnt} images")
        print(f"  Total Foto: {dataset_stats['total']} images")
        print("=" * 60)

if __name__ == "__main__":
    main()
