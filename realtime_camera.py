"""
Realtime Camera Vehicle Detection (OpenCV + PyTorch CNN)
Deteksi jenis kendaraan (Mobil, Sepeda Motor, Bus, Truk) secara langsung dari webcam!

Cara Menjalankan:
    python realtime_camera.py

Kontrol Keyboard:
    [Q] / [ESC] : Keluar
    [S]         : Simpan snapshot gambar
    [SPACE]     : Pause / Resume deteksi
    [M]         : Toggle mode (ROI Kotak Tengah vs Full Frame)
"""

import sys
import os
import time
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ─── Model Architecture (High-Accuracy PyTorch CNN) ──────────────────────────
class CNNModel(nn.Module):
    def __init__(self, img_size=(128, 128), num_classes=4, pretrained=False):
        super(CNNModel, self).__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        
        try:
            import torchvision.models as models
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = models.mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            feature_dim = 576
        except Exception:
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.05),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.1),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.15),
            )
            feature_dim = 128 * (img_size[0] // 8) * (img_size[1] // 8)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


# ─── Mapping Kelas & Warna ───────────────────────────────────────────────────
CLASS_NAMES_ID = {
    'car':        'Mobil',
    'motorcycle': 'Sepeda Motor',
    'bus':        'Bus',
    'truck':      'Truk',
}

CLASS_COLORS = {
    'Mobil':        (0, 200, 255),    # Cyan/Kuning
    'Sepeda Motor': (255, 120, 0),    # Biru
    'Bus':          (0, 220, 100),    # Hijau
    'Truk':         (50, 50, 255),    # Merah
    'Tidak Yakin':  (180, 180, 180),  # Abu-abu
}


def draw_corner_rect(img, pt1, pt2, color, thickness=2, corner_len=25):
    """Menggambar bounding box dengan sudut modern ala HUD / scanner"""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Garis tipis kotak luar
    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 60), 1)
    
    # Sudut Kiri Atas
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thickness)
    
    # Sudut Kanan Atas
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thickness)
    
    # Sudut Kiri Bawah
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thickness)
    
    # Sudut Kanan Bawah
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thickness)


def main():
    print("=" * 60)
    print("  🚗 DETEKSI KENDARAAN REALTIME (PyTorch CNN + OpenCV)")
    print("=" * 60)
    
    # Cek ketersediaan model
    model_path = 'models/cnn_model.pth'
    if not os.path.exists(model_path):
        print(f"[ERROR] Model '{model_path}' tidak ditemukan! Silakan train model terlebih dahulu.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Memuat model dari: {model_path} (Device: {device})")
    
    checkpoint = torch.load(model_path, map_location=device)
    img_size = checkpoint.get('img_size', (64, 64))
    num_classes = checkpoint.get('num_classes', 4)
    idx_to_name = checkpoint.get('idx_to_name', {0:'car', 1:'motorcycle', 2:'bus', 3:'truck'})
    
    model = CNNModel(img_size=img_size, num_classes=num_classes)
    # Coba load state_dict
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
    except Exception:
        # Fallback jika arsitektur lama masih tersimpan
        print("[!] Mencoba load format arsitektur kompatibel...")
        # Simple fallback
        class LegacyCNN(nn.Module):
            def __init__(self):
                super(LegacyCNN, self).__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(64 * 8 * 8, 64), nn.ReLU(),
                    nn.Linear(64, num_classes),
                )
            def forward(self, x):
                return self.classifier(self.features(x))
        model = LegacyCNN()
        model.load_state_dict(checkpoint['model_state_dict'])

    model.to(device)
    model.eval()
    print("[✓] Model siap!")

    # Buka webcam
    print("[*] Mengakses webcam (camera index 0)...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Tidak dapat membuka webcam! Pastikan kamera terpasang dan tidak dipakai aplikasi lain.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # State variables
    use_roi = True               # Mode ROI tengah (kotak fokus)
    paused = False
    prev_time = time.time()
    fps_history = deque(maxlen=20)
    smooth_probs = None          # Moving average probabilitas agar tidak jitter
    
    os.makedirs("snapshots", exist_ok=True)
    snapshot_count = 0

    print("\n" + "-" * 50)
    print("  Webcam Aktif! Arahkan kamera ke kendaraan.")
    print("  [Q] Keluar  |  [S] Snapshot  |  [SPACE] Pause  |  [M] Mode")
    print("-" * 50 + "\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Gagal membaca frame dari webcam.")
                break
        
        # Mirror frame agar seperti cermin
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Hitung FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-5)
        prev_time = curr_time
        fps_history.append(fps)
        avg_fps = sum(fps_history) / len(fps_history)

        # Tentukan area input (ROI atau Full Frame)
        if use_roi:
            # Kotak tengah persegi
            box_size = min(int(min(h, w) * 0.65), 450)
            x1 = (w - box_size) // 2
            y1 = (h - box_size) // 2
            x2 = x1 + box_size
            y2 = y1 + box_size
            input_crop = frame[y1:y2, x1:x2]
        else:
            x1, y1, x2, y2 = 0, 0, w, h
            input_crop = frame

        # Preprocessing untuk CNN: BGR (OpenCV) -> RGB -> Resize 64x64 -> Tensor [1, 3, 64, 64]
        crop_rgb = cv2.cvtColor(input_crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb).resize(img_size, Image.BILINEAR)
        crop_arr = np.array(crop_pil, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(crop_arr).permute(2, 0, 1).unsqueeze(0).to(device)

        # Inference CNN
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        # Smoothing probabilitas
        if smooth_probs is None:
            smooth_probs = probs
        else:
            smooth_probs = 0.65 * smooth_probs + 0.35 * probs

        # Ambil prediksi tertinggi
        top_idx = int(np.argmax(smooth_probs))
        top_conf = float(smooth_probs[top_idx])
        raw_name = idx_to_name.get(top_idx, 'car')
        display_name = CLASS_NAMES_ID.get(raw_name, raw_name)

        # Threshold jika confidence terlalu rendah (bukan kendaraan)
        is_uncertain = top_conf < 0.45
        active_label = "Tidak Yakin / Arahkan ke Kendaraan" if is_uncertain else display_name
        box_color = CLASS_COLORS.get(display_name if not is_uncertain else 'Tidak Yakin', (0, 255, 0))

        # ─── GAMBAR UI OVERLAY ────────────────────────────────────────────────
        # 1. Gambar target box di tengah
        if use_roi:
            draw_corner_rect(frame, (x1, y1), (x2, y2), box_color, thickness=3, corner_len=30)
            # Label di atas kotak
            label_text = f"{active_label} ({top_conf*100:.1f}%)" if not is_uncertain else active_label
            cv2.putText(frame, label_text, (x1, max(y1 - 12, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, box_color, 2, cv2.LINE_AA)

        # 2. Panel info samping kiri (Glassmorphism style semi-transparan)
        overlay = frame.copy()
        panel_w = 340
        cv2.rectangle(overlay, (15, 15), (15 + panel_w, 240), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (15, 15), (15 + panel_w, 240), (70, 70, 70), 1)

        # Header panel
        cv2.putText(frame, "DETEKSI KENDARAAN REALTIME", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {avg_fps:.1f} | Mode: {'ROI' if use_roi else 'Full'}", (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

        # Breakdown semua kelas + Progress bar
        bar_y = 100
        for idx in range(num_classes):
            c_name_raw = idx_to_name.get(idx, f'Class_{idx}')
            c_name_id = CLASS_NAMES_ID.get(c_name_raw, c_name_raw)
            c_conf = smooth_probs[idx]
            
            # Text label & persentase
            cv2.putText(frame, f"{c_name_id[:12]:12s}", (30, bar_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{c_conf*100:5.1f}%", (160, bar_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

            # Progress bar background & fill
            bar_x = 220
            bar_max_w = 110
            fill_w = int(bar_max_w * c_conf)
            c_color = CLASS_COLORS.get(c_name_id, (0, 255, 0))
            
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_max_w, bar_y + 12), (50, 50, 50), -1)
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + 12), c_color, -1)
            
            bar_y += 30

        # Footer Petunjuk
        cv2.putText(frame, "[Q] Keluar  [S] Snapshot  [SPACE] Pause  [M] Ganti Mode", (25, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        if paused:
            cv2.putText(frame, "== PAUSED ==", (w//2 - 100, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

        # Tampilkan Window OpenCV
        cv2.imshow("Deteksi Kendaraan - Realtime Camera", frame)

        # Event keyboard
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):  # 'q' atau ESC
            break
        elif key == ord(' '):  # SPACE
            paused = not paused
        elif key in (ord('m'), ord('M')):  # Mode toggle
            use_roi = not use_roi
        elif key in (ord('s'), ord('S')):  # Snapshot
            snapshot_count += 1
            filename = f"snapshots/snapshot_{int(time.time())}_{display_name}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[✓] Snapshot disimpan: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("[*] Aplikasi kamera selesai.")


if __name__ == '__main__':
    main()
