import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision.models as models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

print("="*60, flush=True)
print("TESTING FAST FEATURE EXTRACTION & CLASSIFIER TRAINING", flush=True)
print("="*60, flush=True)

# Set threads
num_cores = os.cpu_count() or 4
torch.set_num_threads(num_cores)
print(f"Using {num_cores} CPU threads for PyTorch", flush=True)

# Load data
print("Loading data...", flush=True)
X_train = np.load('preprocessed_data/X_train_cnn.npy')
y_train = np.load('preprocessed_data/y_train_cnn.npy')
X_test  = np.load('preprocessed_data/X_test_cnn.npy')
y_test  = np.load('preprocessed_data/y_test_cnn.npy')

with open('preprocessed_data/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

idx_to_name = metadata['idx_to_name']
class_names = [idx_to_name[i] for i in range(len(idx_to_name))]

y_train_lbl = np.argmax(y_train, axis=1)
y_test_lbl  = np.argmax(y_test, axis=1)

print(f"Train: {X_train.shape}, Test: {X_test.shape}", flush=True)
print(f"Classes: {idx_to_name}", flush=True)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def extract_features_batch(backbone, data, batch_size=256, target_size=128):
    backbone.eval()
    all_feats = []
    t0 = time.time()
    n = len(data)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = data[i:i+batch_size]
            bx = torch.from_numpy(b).permute(0, 3, 1, 2).float()
            
            # If target_size != current size, interpolate
            if bx.shape[2] != target_size or bx.shape[3] != target_size:
                bx = nn.functional.interpolate(bx, size=(target_size, target_size), mode='bilinear', align_corners=False)
            
            # ImageNet norm
            bx = (bx - IMAGENET_MEAN) / IMAGENET_STD
            
            feats = backbone(bx)
            if feats.ndim > 2:
                feats = torch.flatten(nn.functional.adaptive_avg_pool2d(feats, (1, 1)), 1)
            all_feats.append(feats)
            
            if (i // batch_size) % 10 == 0 or (i + batch_size) >= n:
                print(f"  Processed {min(i+batch_size, n)}/{n} samples ({min(i+batch_size, n)/n*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)
                
    result = torch.cat(all_feats, dim=0)
    print(f"[OK] Feature extraction complete: {result.shape} in {time.time()-t0:.1f}s", flush=True)
    return result

# Let's load MobileNetV3-Small backbone
print("\n[1] Initializing MobileNetV3-Small Backbone...", flush=True)
mobilenet_sm = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
backbone_sm = mobilenet_sm.features
avgpool = mobilenet_sm.avgpool

class BackboneWrapper(nn.Module):
    def __init__(self, features, pool):
        super().__init__()
        self.features = features
        self.pool = pool
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

feature_extractor = BackboneWrapper(backbone_sm, avgpool)

print("Extracting train features...", flush=True)
train_feats = extract_features_batch(feature_extractor, X_train, batch_size=256, target_size=128)

print("Extracting test features...", flush=True)
test_feats = extract_features_batch(feature_extractor, X_test, batch_size=256, target_size=128)

# Train PyTorch Classifier Head
print("\n[2] Training PyTorch Classifier Head...", flush=True)
y_tr_t = torch.from_numpy(y_train_lbl).long()
y_te_t = torch.from_numpy(y_test_lbl).long()

train_loader = DataLoader(TensorDataset(train_feats, y_tr_t), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(test_feats, y_te_t), batch_size=128, shuffle=False)

in_dim = train_feats.shape[1]
classifier_head = nn.Sequential(
    nn.Linear(in_dim, 256),
    nn.BatchNorm1d(256),
    nn.Hardswish(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.Hardswish(),
    nn.Dropout(0.1),
    nn.Linear(128, 4)
)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = optim.AdamW(classifier_head.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

best_acc = 0.0
best_state = None

for epoch in range(1, 41):
    classifier_head.train()
    total_loss, correct, total = 0.0, 0, 0
    for bx, by in train_loader:
        optimizer.zero_grad()
        out = classifier_head(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * bx.size(0)
        correct += (out.argmax(1) == by).sum().item()
        total += by.size(0)
    
    scheduler.step()
    tr_acc = correct / total
    
    # Eval
    classifier_head.eval()
    v_correct, v_total = 0, 0
    with torch.no_grad():
        for bx, by in test_loader:
            out = classifier_head(bx)
            v_correct += (out.argmax(1) == by).sum().item()
            v_total += by.size(0)
    te_acc = v_correct / v_total
    
    if te_acc > best_acc:
        best_acc = te_acc
        best_state = {k: v.cpu().clone() for k, v in classifier_head.state_dict().items()}
        
    if epoch % 5 == 0 or epoch == 1 or te_acc >= best_acc:
        print(f"  Epoch {epoch:02d}/40 - Train Acc: {tr_acc*100:.2f}% - Test Acc: {te_acc*100:.2f}% {'* (Best)' if te_acc >= best_acc else ''}", flush=True)

print(f"\n[OK] Best MobileNetV3-Small Head Test Acc: {best_acc*100:.2f}%", flush=True)

# Also test with Logistic Regression on extracted features
from sklearn.linear_model import LogisticRegression

print("\n[3] Testing Logistic Regression on extracted features...", flush=True)
clf = LogisticRegression(max_iter=1000, C=2.0)
clf.fit(train_feats.numpy(), y_train_lbl)
lr_preds = clf.predict(test_feats.numpy())
lr_acc = accuracy_score(y_test_lbl, lr_preds)
print(f"[OK] LogisticRegression Test Acc: {lr_acc*100:.2f}%", flush=True)
print(classification_report(y_test_lbl, lr_preds, target_names=class_names, digits=4), flush=True)
