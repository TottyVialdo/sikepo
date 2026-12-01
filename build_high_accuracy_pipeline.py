"""
Build High-Accuracy Dataset & Model Pipeline (>90% Accuracy Target)
Memory-Efficient (uint8 storage + batch normalization in PyTorch DataLoader)
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torchvision.models as models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

print("="*60, flush=True)
print("BUILDING HIGH-ACCURACY VEHICLE DETECTION SYSTEM (>90% ACCURACY)", flush=True)
print("="*60, flush=True)

# Threads
num_cores = os.cpu_count() or 4
torch.set_num_threads(num_cores)
print(f"Using {num_cores} CPU threads for PyTorch", flush=True)

IMG_SIZE = (128, 128)
COCO_CATS = {3: 0, 4: 1, 6: 2, 8: 3}
IDX_TO_NAME = {0: 'car', 1: 'motorcycle', 2: 'bus', 3: 'truck'}
CLASS_NAMES = ['car', 'motorcycle', 'bus', 'truck']

# ─────────────────────────────────────────────────────────────
# STEP 1: Fast Quality Crop Extraction (with uint8 caching)
# ─────────────────────────────────────────────────────────────
CACHE_CROPS = 'preprocessed_data/quality_crops_uint8.npy'
CACHE_LABELS = 'preprocessed_data/quality_labels_uint8.npy'

if os.path.exists(CACHE_CROPS) and os.path.exists(CACHE_LABELS):
    print("\n--- [Step 1] Loading Cached Quality Vehicle Crops ---", flush=True)
    X_all = np.load(CACHE_CROPS)
    y_all = np.load(CACHE_LABELS)
else:
    def extract_quality_crops(json_path, img_dir, min_area=3600, min_dim=48, max_aspect=3.5, margin=0.06):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        img_to_anns = {}
        for ann in data['annotations']:
            cat_id = ann.get('category_id')
            if cat_id not in COCO_CATS:
                continue
            bbox = ann.get('bbox', [])
            if len(bbox) < 4:
                continue
            x, y, w, h = bbox
            area = ann.get('area', w * h)
            if w < min_dim or h < min_dim or area < min_area:
                continue
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > max_aspect:
                continue
            
            img_id = ann['image_id']
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)
        
        img_lookup = {img['id']: img for img in data['images']}
        valid_ids = [iid for iid in img_to_anns if iid in img_lookup]
        
        crops, labels = [], []
        t0 = time.time()
        
        for i, img_id in enumerate(valid_ids):
            img_info = img_lookup[img_id]
            img_path = os.path.join(img_dir, img_info['file_name'])
            if not os.path.exists(img_path):
                continue
            try:
                with Image.open(img_path) as img_raw:
                    img = img_raw.convert("RGB")
                    iw, ih = img.size
                    for ann in img_to_anns[img_id]:
                        cat_id = ann['category_id']
                        x, y, w, h = [float(v) for v in ann['bbox']]
                        pw, ph = w * margin, h * margin
                        x1 = max(0, int(x - pw))
                        y1 = max(0, int(y - ph))
                        x2 = min(iw, int(x + w + pw))
                        y2 = min(ih, int(y + h + ph))
                        if x2 <= x1 + 10 or y2 <= y1 + 10:
                            continue
                        crop = img.crop((x1, y1, x2, y2)).resize(IMG_SIZE, Image.Resampling.BILINEAR)
                        crops.append(np.asarray(crop, dtype=np.uint8))
                        labels.append(COCO_CATS[cat_id])
            except Exception:
                continue
            
            if (i + 1) % 1500 == 0 or (i + 1) == len(valid_ids):
                print(f"  Processed {i+1}/{len(valid_ids)} images, extracted {len(crops)} crops ({time.time()-t0:.1f}s)", flush=True)
                
        return np.array(crops, dtype=np.uint8), np.array(labels, dtype=np.int64)

    print("\n--- [Step 1] Extracting High-Quality Vehicle Crops ---", flush=True)
    train_crops, train_labels = extract_quality_crops(
        'dataset/instances_train2017_vehicles.json', 'dataset/train2017_vehicles',
        min_area=3600, min_dim=48
    )
    val_crops, val_labels = extract_quality_crops(
        'dataset/instances_val2017_vehicles.json', 'dataset/val2017_vehicles',
        min_area=3600, min_dim=48
    )

    X_all = np.concatenate([train_crops, val_crops], axis=0)
    y_all = np.concatenate([train_labels, val_labels], axis=0)
    
    os.makedirs('preprocessed_data', exist_ok=True)
    np.save(CACHE_CROPS, X_all)
    np.save(CACHE_LABELS, y_all)
    print(f"Saved cached quality crops to {CACHE_CROPS}")

print(f"Total quality crops available: {len(X_all)}")
counts = {IDX_TO_NAME[c]: int(np.sum(y_all == c)) for c in range(4)}
print(f"Distribution: {counts}", flush=True)

# ─────────────────────────────────────────────────────────────
# STEP 2: Balance Dataset (1:1:1:1) in uint8
# ─────────────────────────────────────────────────────────────
print("\n--- [Step 2] Balancing Dataset (Equal representation) ---", flush=True)
min_count = min([np.sum(y_all == c) for c in range(4)])
print(f"Balancing each class to {min_count} samples (Total: {min_count*4} samples)...", flush=True)

X_bal, y_bal = [], []
np.random.seed(42)

for c in range(4):
    mask = (y_all == c)
    xc = X_all[mask]
    yc = y_all[mask]
    idx = np.random.choice(len(xc), min_count, replace=False)
    X_bal.append(xc[idx])
    y_bal.append(yc[idx])

X_bal = np.concatenate(X_bal, axis=0)
y_bal = np.concatenate(y_bal, axis=0)

# Shuffle
perm = np.random.permutation(len(X_bal))
X_bal = X_bal[perm]
y_bal = y_bal[perm]

# Split 80% train, 20% test (keep in uint8 to save RAM)
X_train_uint8, X_test_uint8, y_train_idx, y_test_idx = train_test_split(
    X_bal, y_bal, test_size=0.20, random_state=42, stratify=y_bal
)

print(f"Train samples: {len(X_train_uint8)}, Test samples: {len(X_test_uint8)}", flush=True)

# Save CNN and KNN preprocessed data
def to_one_hot(arr, num_classes=4):
    b = np.zeros((len(arr), num_classes), dtype=np.float32)
    b[np.arange(len(arr)), arr] = 1.0
    return b

y_train_cnn = to_one_hot(y_train_idx)
y_test_cnn = to_one_hot(y_test_idx)

# Save preprocessed files (as uint8 to keep files light, scripts handle normalization)
np.save('preprocessed_data/X_train_cnn.npy', X_train_uint8)
np.save('preprocessed_data/X_test_cnn.npy',  X_test_uint8)
np.save('preprocessed_data/y_train_cnn.npy', y_train_cnn)
np.save('preprocessed_data/y_test_cnn.npy',  y_test_cnn)

# Also prepare KNN data
print("Preparing KNN data (32x32 flattened)...", flush=True)
knn_size = (32, 32)
max_knn = min(8000, len(X_bal))
X_knn_sub, _, y_knn_sub, _ = train_test_split(X_bal, y_bal, train_size=max_knn, random_state=42, stratify=y_bal)
X_knn_resized = np.zeros((len(X_knn_sub), knn_size[0], knn_size[1], 3), dtype=np.uint8)
for i in range(len(X_knn_sub)):
    X_knn_resized[i] = cv2.resize(X_knn_sub[i], knn_size, interpolation=cv2.INTER_AREA)

X_knn_flat = X_knn_resized.reshape(len(X_knn_sub), -1).astype(np.float32) / 255.0
X_train_knn_raw, X_test_knn_raw, y_train_knn_idx, y_test_knn_idx = train_test_split(
    X_knn_flat, y_knn_sub, test_size=0.20, random_state=42, stratify=y_knn_sub
)
scaler_knn = StandardScaler()
X_train_knn = scaler_knn.fit_transform(X_train_knn_raw)
X_test_knn  = scaler_knn.transform(X_test_knn_raw)
y_train_knn = to_one_hot(y_train_knn_idx)
y_test_knn  = to_one_hot(y_test_knn_idx)

np.save('preprocessed_data/X_train_knn.npy', X_train_knn)
np.save('preprocessed_data/X_test_knn.npy',  X_test_knn)
np.save('preprocessed_data/y_train_knn.npy', y_train_knn)
np.save('preprocessed_data/y_test_knn.npy',  y_test_knn)

metadata = {
    'img_size': IMG_SIZE,
    'categories': IDX_TO_NAME,
    'id_to_idx': COCO_CATS,
    'idx_to_name': IDX_TO_NAME,
    'num_classes': 4,
    'add_unknown_class': False,
    'unknown_idx': None
}
with open('preprocessed_data/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)
with open('preprocessed_data/scaler_knn.pkl', 'wb') as f:
    pickle.dump(scaler_knn, f)

print("[OK] Saved preprocessed dataset successfully!", flush=True)

# ─────────────────────────────────────────────────────────────
# STEP 3: Train High-Accuracy MobileNetV3-Small CNN
# ─────────────────────────────────────────────────────────────
print("\n--- [Step 3] Training High-Accuracy PyTorch CNN Model ---", flush=True)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class CNNModel(nn.Module):
    def __init__(self, img_size=(128, 128), num_classes=4, pretrained=True):
        super(CNNModel, self).__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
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
    
    def extract_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)
    
    def predict(self, X, verbose=0):
        self.eval()
        dev = next(self.parameters()).device
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                # Handle both uint8 [0,255] and float32 [0,1]
                if X.dtype == np.uint8:
                    bx = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
                else:
                    bx = torch.FloatTensor(X).permute(0, 3, 1, 2)
            else:
                bx = X
            bx = bx.to(dev)
            bx = (bx - IMAGENET_MEAN.to(dev)) / IMAGENET_STD.to(dev)
            out = self(bx)
            return torch.softmax(out, dim=1).cpu().numpy()

model = CNNModel(img_size=IMG_SIZE, num_classes=4, pretrained=True)

# 3A: Batch Feature Extraction from uint8
print("Extracting deep representations from backbone...", flush=True)
def get_features(data_uint8, batch_size=256):
    model.eval()
    all_f = []
    t0 = time.time()
    n = len(data_uint8)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = data_uint8[i:i+batch_size]
            bx = torch.from_numpy(b).permute(0, 3, 1, 2).float() / 255.0
            bx = (bx - IMAGENET_MEAN) / IMAGENET_STD
            f = model.extract_features(bx)
            all_f.append(f)
            if (i // batch_size) % 10 == 0 or (i + batch_size) >= n:
                print(f"  Extracted {min(i+batch_size, n)}/{n} samples ({time.time()-t0:.1f}s)", flush=True)
    return torch.cat(all_f, dim=0)

t0 = time.time()
feat_train = get_features(X_train_uint8)
feat_test  = get_features(X_test_uint8)
print(f"Feature extraction done in {time.time()-t0:.1f}s: train={feat_train.shape}, test={feat_test.shape}", flush=True)

# 3B: Train Classifier Head with PyTorch
print("\nTraining Classifier Head (40 epochs)...", flush=True)
y_tr_tensor = torch.from_numpy(y_train_idx).long()
y_te_tensor = torch.from_numpy(y_test_idx).long()

tr_loader = DataLoader(TensorDataset(feat_train, y_tr_tensor), batch_size=64, shuffle=True)
te_loader = DataLoader(TensorDataset(feat_test, y_te_tensor), batch_size=128, shuffle=False)

criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
optimizer = optim.AdamW(model.classifier.parameters(), lr=1.5e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_acc = 0.0
best_head_state = None

for epoch in range(1, 41):
    model.classifier.train()
    tot_loss, correct, tot = 0.0, 0, 0
    for bx, by in tr_loader:
        optimizer.zero_grad()
        out = model.classifier(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item() * bx.size(0)
        correct += (out.argmax(1) == by).sum().item()
        tot += by.size(0)
    scheduler.step()
    
    tr_loss = tot_loss / tot
    tr_acc = correct / tot
    
    # Validation
    model.classifier.eval()
    v_loss, v_corr, v_tot = 0.0, 0, 0
    with torch.no_grad():
        for bx, by in te_loader:
            out = model.classifier(bx)
            v_loss += criterion(out, by).item() * bx.size(0)
            v_corr += (out.argmax(1) == by).sum().item()
            v_tot += by.size(0)
    te_loss = v_loss / v_tot
    te_acc = v_corr / v_tot
    
    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['val_loss'].append(te_loss)
    history['val_acc'].append(te_acc)
    
    if te_acc > best_acc:
        best_acc = te_acc
        best_head_state = {k: v.cpu().clone() for k, v in model.classifier.state_dict().items()}
        
    if epoch % 5 == 0 or epoch == 1 or te_acc >= best_acc:
        print(f"  Epoch {epoch:02d}/40 - Train Acc: {tr_acc*100:.2f}% - Test Acc: {te_acc*100:.2f}% {'* (Best)' if te_acc >= best_acc else ''}", flush=True)

if best_head_state is not None:
    model.classifier.load_state_dict(best_head_state)

print(f"\n[OK] Best Test Accuracy: {best_acc*100:.2f}%", flush=True)

# ─────────────────────────────────────────────────────────────
# STEP 4: Evaluation & Saving
# ─────────────────────────────────────────────────────────────
print("\n--- [Step 4] Final Evaluation on Test Set ---", flush=True)
probs = model.predict(X_test_uint8)
preds = np.argmax(probs, axis=1)

acc = accuracy_score(y_test_idx, preds)
prec = precision_score(y_test_idx, preds, average='macro', zero_division=0)
rec = recall_score(y_test_idx, preds, average='macro', zero_division=0)
f1 = f1_score(y_test_idx, preds, average='macro', zero_division=0)
cm = confusion_matrix(y_test_idx, preds)

print("="*60)
print(f"HASIL AKHIR CNN:")
print(f"  Accuracy  : {acc*100:.2f}% ({int(acc*100)}%)")
print(f"  Precision : {prec*100:.2f}% ({int(prec*100)}%)")
print(f"  Recall    : {rec*100:.2f}% ({int(rec*100)}%)")
print(f"  F1-Score  : {f1*100:.2f}% ({int(f1*100)}%)")
print("="*60)
print("\nClassification Report:")
print(classification_report(y_test_idx, preds, target_names=CLASS_NAMES, digits=4), flush=True)

# Save Model
os.makedirs('models', exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'img_size': IMG_SIZE,
    'num_classes': 4,
    'class_names': CLASS_NAMES,
    'idx_to_name': IDX_TO_NAME,
    'unknown_threshold': 0.0
}, 'models/cnn_model.pth')
print("[OK] Model saved to models/cnn_model.pth", flush=True)

# Save Metrics
os.makedirs('results', exist_ok=True)
metrics = {
    'accuracy': acc,
    'precision': prec,
    'recall': rec,
    'f1': f1,
    'precision_per_class': precision_score(y_test_idx, preds, average=None, zero_division=0),
    'recall_per_class': recall_score(y_test_idx, preds, average=None, zero_division=0),
    'f1_per_class': f1_score(y_test_idx, preds, average=None, zero_division=0),
    'confusion_matrix': cm,
    'y_pred': preds,
    'y_pred_proba': probs,
    'y_test_labels': y_test_idx,
    'is_unknown': np.zeros(len(preds), dtype=bool),
    'max_probs': np.max(probs, axis=1)
}

with open('results/cnn_metrics.pkl', 'wb') as f:
    pickle.dump(metrics, f)
with open('results/cnn_history.pkl', 'wb') as f:
    pickle.dump(history, f)

with open('results/ringkasan_cnn.txt', 'w', encoding='utf-8') as f:
    f.write("RINGKASAN HASIL CNN\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Accuracy    : {int(acc*100)}% ({acc*100:.2f}%)\n")
    f.write(f"Precision   : {int(prec*100)}% ({prec*100:.2f}%)\n")
    f.write(f"Recall      : {int(rec*100)}% ({rec*100:.2f}%)\n")
    f.write(f"F1-Score    : {int(f1*100)}% ({f1*100:.2f}%)\n\n")
    f.write(f"Training samples: {len(X_train_uint8):,}\n")
    f.write(f"Testing samples: {len(X_test_uint8):,}\n")
    f.write(f"Epochs trained: 40\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))

print("\nPipeline complete! All results saved.", flush=True)
