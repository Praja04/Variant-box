# -*- coding: utf-8 -*-
"""
Deteksi Variant Kardus / Box Real-Time Menggunakan Webcam & YOLOv8 + Pembaca MID Hybrid
Model: variant_classifier_v2 (best.pt) - 10 Varian WINGS BAS
Fitur:
  - Deteksi Varian Kardus (YOLOv8)
  - Pembaca MID Hybrid (Barcode Scanner ITF-14 / Code 128 + Fallback EasyOCR)
  - Validasi Kesesuaian Varian vs MID (Match Valid / Mismatch Alert)
  - Async Threaded OCR (Webcam tetap smooth 30+ FPS tanpa patah-patah)
"""

import cv2
import os
import sys
import time
import threading
import queue
from ultralytics import YOLO

# Import MID Reader
try:
    from mid_reader import MIDReader
    HAS_MID_READER = True
except ImportError:
    HAS_MID_READER = False

# ==================== KONFIGURASI ====================
WEBCAM_INDEX = 1        # 0 = webcam utama laptop, 1 = webcam USB eksternal
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CONF_THRESHOLD = 0.55   # Ambang batas deteksi YOLO

# Aktifkan pembaca MID
ENABLE_MID_READER = True

# Path Model YOLOv8 Custom
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.abspath(
    os.path.join(SCRIPT_DIR, '..', 'pallet', 'runs', 'detect', 
                 'pallet_variant_detection', 'variant_classifier_v2', 'weights', 'best.pt')
)

# Palet warna per kelas (BGR)
CLASS_COLORS = {
    0: (255, 128, 0),    # Cyan/Biru muda - Sachet_20gr_LunchBox
    1: (0, 200, 255),    # Kuning emas - Variant_YB77
    2: (0, 255, 100),    # Hijau neon - Variant_BB725
    3: (0, 220, 0),      # Hijau - Variant_YB_P_700_G
    4: (255, 120, 0),    # Biru - Variant_BB_P_270G_H
    5: (0, 0, 255),      # Merah - Variant_YB_P_700G_NONPROMO
    6: (180, 50, 0),     # Biru Tua - Variant_YB_P_550G_H
    7: (0, 140, 255),    # Orange - Variant_YB_P_250_G
    8: (200, 50, 180),   # Ungu - Variant_BB_P_77G_H_N
    9: (180, 105, 255),  # Pink - Variant_YB_P_1000G
}


class AsyncMIDWorker:
    """Worker background untuk menjalankan OCR / Barcode tanpa membuat video lag."""
    def __init__(self, reader: 'MIDReader'):
        self.reader = reader
        self.tasks = queue.Queue(maxsize=2)
        self.latest_results = {}  # {box_id or variant_name: result}
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _worker_loop(self):
        while self.running:
            try:
                task = self.tasks.get(timeout=0.2)
                crop_img, exp_variant, box_key = task
                res = self.reader.inspect(crop_img, expected_variant=exp_variant)
                if res and res.get("mid"):
                    self.latest_results[box_key] = res
                self.tasks.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[AsyncMIDWorker] Error: {e}")

    def enqueue(self, crop_img, exp_variant, box_key):
        if not self.tasks.full():
            self.tasks.put_nowait((crop_img.copy(), exp_variant, box_key))

    def get_result(self, box_key):
        return self.latest_results.get(box_key)

    def stop(self):
        self.running = False


def draw_hud(frame, detected_variants, fps, enable_mid):
    """Menggambar panel informasi (HUD) di bagian atas frame"""
    h, w = frame.shape[:2]
    
    # Header bar semi-transparan
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    
    # Garis aksen bawah header
    cv2.line(frame, (0, 55), (w, 55), (0, 200, 255), 2)
    
    # Tampilkan FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 200), 2)
    
    # Status MID Reader
    mid_status_str = "[MID: ON]" if enable_mid else "[MID: OFF]"
    mid_color = (0, 255, 0) if enable_mid else (140, 140, 140)
    cv2.putText(frame, mid_status_str, (160, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, mid_color, 2)

    # Tampilkan Status Deteksi
    if detected_variants:
        text_variants = ", ".join(f"{name} ({count})" for name, count in detected_variants.items())
        status_text = f"Box: {text_variants}"
        color = (0, 255, 0)
    else:
        status_text = "Mencari Kardus..."
        color = (180, 180, 180)
        
    cv2.putText(frame, status_text, (310, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, color, 2)
    
    # Petunjuk di pojok kanan atas
    cv2.putText(frame, "M: Toggle MID | Q: Keluar", (w - 280, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)


def main():
    print("=" * 65)
    print("      DETEKSI VARIANT KARDUS WEBCAM + PEMBACA MID (YOLOv8)      ")
    print("=" * 65)

    # 1. Cek & Muat Model YOLO
    model_path = DEFAULT_MODEL
    if not os.path.exists(model_path):
        print(f"[PERINGATAN] Model custom tidak ditemukan di:\n  {model_path}")
        fallback_model = os.path.join(SCRIPT_DIR, "yolov8n.pt")
        if os.path.exists(fallback_model):
            print(f"[INFO] Menggunakan model fallback: {fallback_model}")
            model_path = fallback_model
        else:
            print("[ERROR] File model tidak ditemukan. Pastikan path model benar!")
            return

    print(f"[INFO] Memuat model YOLO: {model_path}")
    try:
        model = YOLO(model_path)
        print("✓ Model YOLO berhasil dimuat!")
        print(f"[INFO] Daftar Kelas Model: {model.names}")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model YOLO: {e}")
        return

    # 2. Inisialisasi MID Reader
    mid_reader = None
    mid_worker = None
    use_mid = ENABLE_MID_READER and HAS_MID_READER
    if use_mid:
        try:
            print("[INFO] Mengaktifkan Pembaca MID (Barcode + EasyOCR)...")
            mid_reader = MIDReader(use_barcode=True, use_ocr=True, ocr_gpu=False)
            mid_worker = AsyncMIDWorker(mid_reader)
            print("✓ Pembaca MID aktif dan siap!")
        except Exception as e:
            print(f"[PERINGATAN] Gagal inisialisasi MID Reader: {e}")
            use_mid = False

    # 3. Buka Webcam
    print(f"\n[INFO] Membuka Webcam (Index {WEBCAM_INDEX})...")
    cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        print(f"[ERROR] Tidak dapat membuka webcam dengan index {WEBCAM_INDEX}!")
        print("[TIPS] Coba ubah nilai WEBCAM_INDEX menjadi 0 atau 1.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"✓ Webcam siap! Resolusi: {actual_w}x{actual_h}")
    print("\n[PETUNJUK]:")
    print(" - Arahkan kamera ke kardus/kemasan produk.")
    print(" - Tekan tombol 'M' untuk On/Off pembaca MID.")
    print(" - Tekan tombol 'Q' untuk keluar.\n")

    window_name = "Deteksi Variant & MID Kardus - WINGS BAS"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 576)

    prev_time = time.time()
    fps = 0.0
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            frame_count += 1
            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 1e-5))
            prev_time = curr_time

            # Prediksi YOLO
            results = model.predict(source=frame, conf=CONF_THRESHOLD, verbose=False)
            detected_variants = {}

            for r in results:
                boxes = r.boxes
                for idx, box in enumerate(boxes):
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    cls_name = model.names.get(cls_id, f"Class_{cls_id}")

                    detected_variants[cls_name] = detected_variants.get(cls_name, 0) + 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    color = CLASS_COLORS.get(cls_id % len(CLASS_COLORS), (0, 255, 0))

                    # 1. Gambar Bounding Box Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                    # 2. Label Varian YOLO
                    label_text = f"{cls_name} ({conf*100:.1f}%)"
                    (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    tag_y1 = max(0, y1 - th - baseline - 8)
                    cv2.rectangle(frame, (x1, tag_y1), (min(frame.shape[1], x1 + tw + 10), y1), color, -1)
                    cv2.putText(frame, label_text, (x1 + 5, y1 - baseline - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

                    # 3. Proses Pembaca MID
                    if use_mid and mid_reader and mid_worker:
                        box_key = f"box_{idx}_{cls_name}"
                        
                        # Crop box dengan aman
                        bx1, by1 = max(0, x1), max(0, y1)
                        bx2, by2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                        box_crop = frame[by1:by2, bx1:bx2]

                        # Coba baca barcode secara instan (hanya butuh ~5-10ms)
                        fast_bc = mid_reader.read_barcode(box_crop)
                        if fast_bc:
                            mid_info = mid_reader.resolve_mid_info(fast_bc["text"])
                            is_match = (cls_name.lower() in str(mid_info.get("variant_key", "")).lower())
                            res = {
                                "status": "MATCH_VALID" if is_match else "MISMATCH_ALERT",
                                "mid": mid_info.get("mid"),
                                "source": fast_bc["source"],
                                "confidence": 1.0,
                                "match": is_match
                            }
                            mid_worker.latest_results[box_key] = res

                        # Kirim ke background worker (untuk OCR) setiap beberapa frame jika barcode belum terbaca
                        elif frame_count % 15 == 0 and box_crop.size > 0:
                            mid_worker.enqueue(box_crop, cls_name, box_key)

                        # Tampilkan hasil MID jika ada
                        mid_res = mid_worker.get_result(box_key)
                        if mid_res:
                            mid_reader.draw_hud(frame, mid_res, bbox=(x1, y1, x2, y2))

            # HUD Header
            draw_hud(frame, detected_variants, fps, use_mid)

            # Tampilkan Video
            cv2.imshow(window_name, frame)

            # Keyboard handler
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q'), 27]:
                print("[INFO] Program dihentikan oleh pengguna.")
                break
            elif key in [ord('m'), ord('M')]:
                use_mid = not use_mid
                print(f"[INFO] MID Reader: {'AKTIF' if use_mid else 'NONAKTIF'}")

    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan via keyboard interrupt.")
    finally:
        if mid_worker:
            mid_worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Selesai.")

if __name__ == "__main__":
    main()
