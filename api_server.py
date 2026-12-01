"""
Flask API Backend - Deteksi Kendaraan (PyTorch CNN)
Mendukung upload gambar dan webcam realtime stream (base64 & multipart form-data)
Supports both EfficientNet-B0 and MobileNetV3-Small architectures.
"""

import sys
import os
import io
import base64
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ─── ImageNet normalization constants ─────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─── Model Architectures ─────────────────────────────────────────────────────

def build_mobilenetv3_standard(num_classes=4):
    """MobileNetV3-Small with 256->128 head (used by 04_cnn_model.py & build_high_accuracy_pipeline.py)."""
    import torchvision.models as models
    backbone = models.mobilenet_v3_small(weights=None)
    
    class StandardModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = backbone.features
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(576, 256),
                nn.BatchNorm1d(256),
                nn.Hardswish(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.Hardswish(),
                nn.Dropout(0.1),
                nn.Linear(128, num_classes),
            )
        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            return self.classifier(x)
            
    return StandardModel()


def build_efficientnet_b0(num_classes=4):
    """EfficientNet-B0 with custom classifier (matches train_90plus.py)."""
    import torchvision.models as models
    backbone = models.efficientnet_b0(weights=None)
    in_features = backbone.classifier[1].in_features  # 1280
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return backbone


def build_mobilenetv3(num_classes=4):
    """MobileNetV3-Small with custom classifier (legacy)."""
    import torchvision.models as models
    backbone = models.mobilenet_v3_small(weights=None)
    backbone.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(576, 256),
        nn.BatchNorm1d(256),
        nn.Hardswish(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )
    # Add avgpool wrapper
    class Wrapper(nn.Module):
        def __init__(self, features, avgpool, classifier):
            super().__init__()
            self.features = features
            self.avgpool = avgpool
            self.classifier = classifier
        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            return self.classifier(x)
    
    return Wrapper(backbone.features, nn.AdaptiveAvgPool2d((1,1)), backbone.classifier)


def build_mobilenetv3_legacy(num_classes=4):
    """MobileNetV3-Small with legacy 512->128 classifier head."""
    import torchvision.models as models
    backbone = models.mobilenet_v3_small(weights=None)
    
    class LegacyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = backbone.features
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(576, 512),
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
            return self.classifier(x)
    
    return LegacyModel()


# ─── Globals ──────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'models/cnn_model.pth'

NAME_ID_TO_DISPLAY = {
    'car':        'Mobil',
    'motorcycle': 'Sepeda Motor',
    'bus':        'Bus',
    'truck':      'Truk',
}

model = None
IMG_SIZE = (224, 224)
NUM_CLASSES = 4
CLASS_NAMES = ['car', 'motorcycle', 'bus', 'truck']
IDX_TO_NAME = {0: 'car', 1: 'motorcycle', 2: 'bus', 3: 'truck'}
MODEL_TYPE = 'unknown'
TEST_ACCURACY = None


def load_cnn_model():
    global model, IMG_SIZE, NUM_CLASSES, CLASS_NAMES, IDX_TO_NAME, MODEL_TYPE, TEST_ACCURACY
    if not os.path.exists(MODEL_PATH):
        print(f"[!] Warning: Model {MODEL_PATH} belum ada.")
        return False

    print(f"[*] Loading model dari {MODEL_PATH}...")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    IMG_SIZE    = checkpoint.get('img_size', (224, 224))
    NUM_CLASSES = checkpoint.get('num_classes', 4)
    CLASS_NAMES = checkpoint.get('class_names', ['car', 'motorcycle', 'bus', 'truck'])
    IDX_TO_NAME = checkpoint.get('idx_to_name', {0: 'car', 1: 'motorcycle', 2: 'bus', 3: 'truck'})
    MODEL_TYPE  = checkpoint.get('model_type', 'unknown')
    TEST_ACCURACY = checkpoint.get('test_accuracy', None)

    # Try architectures in order: MobileNetV3 (standard), EfficientNet-B0, MobileNetV3 (new), MobileNetV3 (legacy)
    architectures = [
        ('mobilenetv3_standard', lambda: build_mobilenetv3_standard(NUM_CLASSES)),
        ('efficientnet_b0', lambda: build_efficientnet_b0(NUM_CLASSES)),
        ('mobilenetv3_new', lambda: build_mobilenetv3(NUM_CLASSES)),
        ('mobilenetv3_legacy', lambda: build_mobilenetv3_legacy(NUM_CLASSES)),
    ]

    loaded = False
    for arch_name, build_fn in architectures:
        try:
            new_model = build_fn()
            new_model.load_state_dict(checkpoint['model_state_dict'])
            MODEL_TYPE = arch_name
            model = new_model
            loaded = True
            print(f"[OK] Loaded with architecture: {arch_name}")
            break
        except Exception as e:
            print(f"[!] {arch_name} failed: {e}")
            continue

    if not loaded:
        print("[FAIL] Could not load model with any known architecture!")
        return False

    if TEST_ACCURACY is None and os.path.exists('results/cnn_metrics.pkl'):
        try:
            import pickle
            with open('results/cnn_metrics.pkl', 'rb') as f:
                metrics_data = pickle.load(f)
                TEST_ACCURACY = metrics_data.get('accuracy', None)
        except Exception:
            pass

    model.to(device)
    model.eval()
    acc_str = f"{TEST_ACCURACY*100:.2f}%" if TEST_ACCURACY else "N/A"
    print(f"[OK] Model ready! Arch={MODEL_TYPE}, Classes={CLASS_NAMES}, "
          f"Device={device}, ImgSize={IMG_SIZE}, TestAcc={acc_str}")
    return True


load_cnn_model()


# ─── Helper: preprocess gambar ────────────────────────────────────────────────
def preprocess_image(image_input) -> torch.Tensor:
    """
    Menerima bytes atau PIL Image, resize ke IMG_SIZE, apply ImageNet normalization,
    convert ke Tensor [1, 3, H, W]
    """
    if isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input)).convert('RGB')
    elif isinstance(image_input, Image.Image):
        img = image_input.convert('RGB')
    else:
        raise ValueError("Format input gambar tidak valid")

    target_h, target_w = IMG_SIZE if isinstance(IMG_SIZE, tuple) else (IMG_SIZE, IMG_SIZE)
    img = img.resize((target_w, target_h), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0

    # Apply ImageNet normalization
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std  = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std

    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor.unsqueeze(0).to(device)


# ─── Flask App ────────────────────────────────────────────────────────────────
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path='')
CORS(app)


@app.route('/')
def serve_index():
    return send_from_directory(STATIC_DIR, 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    acc_str = f"{TEST_ACCURACY*100:.2f}%" if TEST_ACCURACY else "N/A"
    metrics_summary = {}
    if os.path.exists('results/cnn_metrics.pkl'):
        try:
            import pickle
            with open('results/cnn_metrics.pkl', 'rb') as f:
                m = pickle.load(f)
                prec_list = m.get('precision_per_class', [0, 0, 0, 0])
                rec_list  = m.get('recall_per_class', [0, 0, 0, 0])
                f1_list   = m.get('f1_per_class', [0, 0, 0, 0])
                metrics_summary = {
                    'accuracy': f"{m.get('accuracy', 0)*100:.2f}%",
                    'precision': f"{m.get('precision', 0)*100:.2f}%",
                    'recall': f"{m.get('recall', 0)*100:.2f}%",
                    'f1': f"{m.get('f1', 0)*100:.2f}%",
                    'class_metrics': [
                        {
                            'name': 'Mobil',
                            'precision': f"{float(prec_list[0])*100:.2f}%",
                            'recall': f"{float(rec_list[0])*100:.2f}%",
                            'f1': f"{float(f1_list[0])*100:.2f}%"
                        },
                        {
                            'name': 'Sepeda Motor',
                            'precision': f"{float(prec_list[1])*100:.2f}%",
                            'recall': f"{float(rec_list[1])*100:.2f}%",
                            'f1': f"{float(f1_list[1])*100:.2f}%"
                        },
                        {
                            'name': 'Bus',
                            'precision': f"{float(prec_list[2])*100:.2f}%",
                            'recall': f"{float(rec_list[2])*100:.2f}%",
                            'f1': f"{float(f1_list[2])*100:.2f}%"
                        },
                        {
                            'name': 'Truk',
                            'precision': f"{float(prec_list[3])*100:.2f}%",
                            'recall': f"{float(rec_list[3])*100:.2f}%",
                            'f1': f"{float(f1_list[3])*100:.2f}%"
                        }
                    ]
                }
        except Exception:
            pass

    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'model_type': MODEL_TYPE,
        'test_accuracy': acc_str,
        'classes': [NAME_ID_TO_DISPLAY.get(c, c) for c in CLASS_NAMES],
        'device': str(device),
        'img_size': list(IMG_SIZE) if isinstance(IMG_SIZE, tuple) else [IMG_SIZE, IMG_SIZE],
        'metrics': metrics_summary
    })


@app.route('/api/reload', methods=['POST', 'GET'])
def reload_model_route():
    success = load_cnn_model()
    return jsonify({'success': success, 'message': 'Model reloaded' if success else 'Failed to load model'})


@app.route('/api/detect', methods=['POST'])
def detect():
    """
    POST /api/detect
    Mendukung:
    1. multipart/form-data dengan field 'image' (file upload)
    2. application/json dengan field 'image' (data URL base64 dari webcam)
    """
    if model is None:
        load_cnn_model()
        if model is None:
            return jsonify({'error': 'Model belum siap atau belum dilatih'}), 503

    try:
        # Cek apakah request berupa JSON (base64 webcam)
        if request.is_json:
            data = request.get_json()
            image_data = data.get('image', '')
            if not image_data:
                return jsonify({'error': 'Field image (base64) kosong'}), 400

            # Hilangkan prefix data:image/...;base64, jika ada
            if ',' in image_data:
                image_data = image_data.split(',', 1)[1]

            file_bytes = base64.b64decode(image_data)

        # Request multipart/form-data (file upload)
        elif 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({'error': 'Nama file kosong'}), 400
            file_bytes = file.read()
        else:
            return jsonify({'error': 'Tidak ada gambar yang dikirim (kirim file atau base64 JSON)'}), 400

        tensor = preprocess_image(file_bytes)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]

        probs_np = probs.cpu().numpy()

        all_predictions = []
        for idx, conf in enumerate(probs_np):
            raw_name     = IDX_TO_NAME.get(idx, f'Class_{idx}')
            display_name = NAME_ID_TO_DISPLAY.get(raw_name, raw_name)
            all_predictions.append({
                'label':      display_name,
                'confidence': float(conf)
            })

        # Urutkan dari confidence tertinggi
        all_predictions.sort(key=lambda x: x['confidence'], reverse=True)
        top = all_predictions[0]

        # Uncertainty check
        is_uncertain = top['confidence'] < 0.40

        return jsonify({
            'top': top,
            'all': all_predictions,
            'is_uncertain': is_uncertain
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Flask API Server - Deteksi Kendaraan")
    print("=" * 50)
    print(f"  Endpoint: http://localhost:5000/api/detect")
    print(f"  Health:   http://localhost:5000/api/health")
    print(f"  Frontend: http://localhost:5000/")
    print(f"  Model:    {MODEL_PATH}")
    print(f"  Arch:     {MODEL_TYPE}")
    print(f"  Classes:  {CLASS_NAMES}")
    print(f"  ImgSize:  {IMG_SIZE}")
    acc_str = f"{TEST_ACCURACY*100:.2f}%" if TEST_ACCURACY else "N/A"
    print(f"  Accuracy: {acc_str}")
    print(f"  Normalization: ImageNet (mean={IMAGENET_MEAN}, std={IMAGENET_STD})")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False)
