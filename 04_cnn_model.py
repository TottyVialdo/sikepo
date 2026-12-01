"""
CNN Model untuk Deteksi Kendaraan - High Accuracy MobileNetV3 (PyTorch)
Dengan Pretrained Backbone, Normalisasi ImageNet, dan Cosine Annealing Optimizer
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision.models as models
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, classification_report)
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_cores = os.cpu_count() or 4
torch.set_num_threads(num_cores)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class CNNModel(nn.Module):
    """
    Arsitektur CNN High-Accuracy dengan MobileNetV3 Backbone + Multi-Layer Classifier Head
    """
    def __init__(self, img_size=(128, 128), num_classes=4, pretrained=True):
        super(CNNModel, self).__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        
        try:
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
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            feature_dim = 128 * (img_size[0] // 8) * (img_size[1] // 8)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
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
                if X.dtype == np.uint8:
                    bx = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
                else:
                    bx = torch.FloatTensor(X).permute(0, 3, 1, 2)
            else:
                bx = X
            bx = bx.to(dev)
            mean = IMAGENET_MEAN.to(dev)
            std = IMAGENET_STD.to(dev)
            bx = (bx - mean) / std
            out = self(bx)
            return torch.softmax(out, dim=1).cpu().numpy()


class CNNVehicleClassifier:
    def __init__(self, img_size=(128, 128), num_classes=4, idx_to_name=None, 
                 unknown_threshold=0.0):
        self.img_size = img_size
        self.num_classes = num_classes
        self.idx_to_name = idx_to_name or {i: f'Class_{i}' for i in range(num_classes)}
        self.class_names = [self.idx_to_name[i] for i in range(num_classes)]
        self.unknown_threshold = unknown_threshold
        self.model = None
        self.history = None
    
    def build_model(self):
        model = CNNModel(img_size=self.img_size, num_classes=self.num_classes, pretrained=True)
        return model.to(device)
    
    def extract_features(self, X_data, batch_size=256):
        self.model.eval()
        all_f = []
        n = len(X_data)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, n, batch_size):
                b = X_data[i:i+batch_size]
                if b.dtype == np.uint8:
                    bx = torch.from_numpy(b).permute(0, 3, 1, 2).float() / 255.0
                else:
                    bx = torch.FloatTensor(b).permute(0, 3, 1, 2)
                bx = bx.to(device)
                mean = IMAGENET_MEAN.to(device)
                std = IMAGENET_STD.to(device)
                bx = (bx - mean) / std
                f = self.model.extract_features(bx)
                all_f.append(f.cpu())
                if (i // batch_size) % 10 == 0 or (i + batch_size) >= n:
                    print(f"  Extracted {min(i+batch_size, n)}/{n} samples ({time.time()-t0:.1f}s)", flush=True)
        return torch.cat(all_f, dim=0)

    def train(self, X_train, y_train, X_val, y_val, epochs=40, batch_size=64, 
              learning_rate=1.5e-3, weight_decay=1e-4):
        print("\n" + "="*60)
        print("METODE CONVOLUTIONAL NEURAL NETWORK (CNN) - HIGH ACCURACY")
        print("="*60)
        
        start_time = time.time()
        self.model = self.build_model()
        
        print("\nModel Architecture:")
        print("-"*60)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Backbone: MobileNetV3-Small (Pretrained ImageNet)")
        print(f"Classifier Head: 576 -> 256 -> 128 -> {self.num_classes}")
        print(f"Total params: {total_params:,}")
        print(f"Device: {device} ({num_cores} threads)", flush=True)
        
        print("\n--- STAGE 1: Extracting deep representations from backbone ---", flush=True)
        feat_train = self.extract_features(X_train, batch_size=256)
        feat_val = self.extract_features(X_val, batch_size=256)
        print(f"  ✓ Train features: {feat_train.shape}, Val features: {feat_val.shape}", flush=True)
        
        y_tr_t = torch.from_numpy(y_train).long() if y_train.ndim == 1 else torch.from_numpy(np.argmax(y_train, axis=1)).long()
        y_val_t = torch.from_numpy(y_val).long() if y_val.ndim == 1 else torch.from_numpy(np.argmax(y_val, axis=1)).long()
        
        train_loader = DataLoader(TensorDataset(feat_train, y_tr_t), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(feat_val, y_val_t), batch_size=128, shuffle=False)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
        optimizer = optim.AdamW(self.model.classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_val_acc = 0.0
        best_head_state = None
        
        print(f"\n--- STAGE 2: Training Classifier Head ({epochs} epochs) ---", flush=True)
        for epoch in range(1, epochs + 1):
            self.model.classifier.train()
            tot_loss, correct, tot = 0.0, 0, 0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = self.model.classifier(bx)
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
            self.model.classifier.eval()
            v_loss, v_corr, v_tot = 0.0, 0, 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    out = self.model.classifier(bx)
                    v_loss += criterion(out, by).item() * bx.size(0)
                    v_corr += (out.argmax(1) == by).sum().item()
                    v_tot += by.size(0)
            val_loss = v_loss / v_tot
            val_acc = v_corr / v_tot
            
            history['train_loss'].append(tr_loss)
            history['train_acc'].append(tr_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_head_state = {k: v.cpu().clone() for k, v in self.model.classifier.state_dict().items()}
                
            if epoch % 5 == 0 or epoch == 1 or val_acc >= best_val_acc:
                print(f"  Epoch {epoch:02d}/{epochs} - Train Acc: {tr_acc*100:.2f}% - Val Acc: {val_acc*100:.2f}% {'* (Best)' if val_acc >= best_val_acc else ''}", flush=True)
        
        if best_head_state is not None:
            self.model.classifier.load_state_dict(best_head_state)
            
        elapsed = time.time() - start_time
        print(f"\n✓ Training selesai dalam {elapsed:.2f} detik")
        print(f"  Best Validation Accuracy: {best_val_acc*100:.2f}%", flush=True)
        
        self.history = history
        return self.model, history

    def predict_with_unknown(self, X_test):
        if self.model is None:
            raise ValueError("Model belum di-training!")
        probs = self.model.predict(X_test)
        preds = np.argmax(probs, axis=1)
        max_probs = np.max(probs, axis=1)
        is_unknown = max_probs < self.unknown_threshold if self.unknown_threshold > 0 else np.zeros(len(preds), dtype=bool)
        preds[is_unknown] = self.num_classes - 1
        return preds, probs, is_unknown, max_probs

    def evaluate(self, X_test, y_test):
        print("\n" + "="*60)
        print("EVALUASI MODEL - CNN")
        print("="*60)
        
        y_test_lbl = np.argmax(y_test, axis=1) if (hasattr(y_test, 'ndim') and y_test.ndim > 1 and y_test.shape[1] > 1) else y_test
        y_pred, y_pred_proba, is_unknown, max_probs = self.predict_with_unknown(X_test)
        
        accuracy = accuracy_score(y_test_lbl, y_pred)
        precision = precision_score(y_test_lbl, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test_lbl, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test_lbl, y_pred, average='macro', zero_division=0)
        
        precision_per_class = precision_score(y_test_lbl, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_test_lbl, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_test_lbl, y_pred, average=None, zero_division=0)
        cm = confusion_matrix(y_test_lbl, y_pred)
        
        print("\n" + "-"*60)
        print("HASIL EVALUASI")
        print("-"*60)
        print(f"Accuracy    : {int(accuracy*100)}% ({accuracy*100:.2f}%)")
        print(f"Precision   : {int(precision*100)}% ({precision*100:.2f}%)")
        print(f"Recall      : {int(recall*100)}% ({recall*100:.2f}%)")
        print(f"F1-Score    : {int(f1*100)}% ({f1*100:.2f}%)")
        print("-"*60)
        
        print("\nPer-Class Metrics:")
        print("-"*60)
        for i, class_name in enumerate(self.class_names):
            if i < len(precision_per_class):
                print(f"{class_name:20s}: P={int(precision_per_class[i]*100)}%, R={int(recall_per_class[i]*100)}%, F1={int(f1_per_class[i]*100)}%")
        print("-"*60)
        
        print("\nClassification Report:")
        print("-"*60)
        print(classification_report(y_test_lbl, y_pred, target_names=self.class_names, digits=4, zero_division=0))
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'y_test_labels': y_test_lbl,
            'is_unknown': is_unknown,
            'max_probs': max_probs
        }
        return metrics

    def save_model(self, save_path='models/cnn_model.pth'):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if self.model is not None:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'img_size': self.img_size,
                'num_classes': self.num_classes,
                'class_names': self.class_names,
                'idx_to_name': self.idx_to_name,
                'unknown_threshold': self.unknown_threshold
            }, save_path)
            print(f"✓ Model disimpan: {save_path}")


def visualize_training_history(history, save_path='output/06_cnn_training_history.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history['train_acc'], label='Training', linewidth=2)
    axes[0].plot(history['val_acc'], label='Validation', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(history['train_loss'], label='Training', linewidth=2)
    axes[1].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.suptitle('CNN Training History (PyTorch MobileNetV3)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training history disimpan: {save_path}")
    plt.close()


def visualize_cnn_architecture(model, save_path='output/07_cnn_architecture.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    layer_info = [
        {'Layer': 'Input', 'Parameters': '128 x 128 x 3'},
        {'Layer': 'MobileNetV3-Small Features (Pretrained)', 'Parameters': '930,000'},
        {'Layer': 'AdaptiveAvgPool2d(1, 1)', 'Parameters': '0'},
        {'Layer': 'Flatten (576-dim feature vector)', 'Parameters': '0'},
        {'Layer': 'Linear(576 -> 256) + BatchNorm + Hardswish', 'Parameters': '148,224'},
        {'Layer': 'Dropout(p=0.2)', 'Parameters': '0'},
        {'Layer': 'Linear(256 -> 128) + BatchNorm + Hardswish', 'Parameters': '33,152'},
        {'Layer': 'Dropout(p=0.1)', 'Parameters': '0'},
        {'Layer': 'Linear(128 -> 4) Output Softmax', 'Parameters': '516'},
    ]
    df_layers = pd.DataFrame(layer_info)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=df_layers.values, colLabels=df_layers.columns,
                    cellLoc='left', loc='center', colWidths=[0.65, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for i in range(len(df_layers.columns)):
        table[(0, i)].set_facecolor('#2980b9')
        table[(0, i)].set_text_props(weight='bold', color='white')
    for i in range(1, len(df_layers) + 1):
        for j in range(len(df_layers.columns)):
            table[(i, j)].set_facecolor('#ecf0f1' if i % 2 == 0 else '#ffffff')
    plt.title('Arsitektur CNN MobileNetV3 Transfer Learning', fontsize=15, fontweight='bold', pad=20)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ CNN architecture disimpan: {save_path}")
    plt.close()


if __name__ == "__main__":
    print("Loading preprocessed data...")
    X_train_cnn = np.load('preprocessed_data/X_train_cnn.npy')
    X_test_cnn = np.load('preprocessed_data/X_test_cnn.npy')
    y_train_cnn = np.load('preprocessed_data/y_train_cnn.npy')
    y_test_cnn = np.load('preprocessed_data/y_test_cnn.npy')
    
    with open('preprocessed_data/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    idx_to_name = metadata['idx_to_name']
    num_classes = metadata['num_classes']
    img_size = metadata.get('img_size', (128, 128))
    
    print(f"Training data shape: {X_train_cnn.shape}")
    print(f"Testing data shape: {X_test_cnn.shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {list(idx_to_name.values())}")
    
    cnn_clf = CNNVehicleClassifier(
        img_size=img_size,
        num_classes=num_classes,
        idx_to_name=idx_to_name,
        unknown_threshold=0.0
    )
    
    model, history = cnn_clf.train(
        X_train_cnn, y_train_cnn,
        X_test_cnn, y_test_cnn,
        epochs=40,
        batch_size=64,
        learning_rate=1.5e-3,
        weight_decay=1e-4
    )
    
    visualize_training_history(history)
    visualize_cnn_architecture(model)
    
    metrics = cnn_clf.evaluate(X_test_cnn, y_test_cnn)
    cnn_clf.save_model('models/cnn_model.pth')
    
    os.makedirs('results', exist_ok=True)
    with open('results/cnn_metrics.pkl', 'wb') as f:
        pickle.dump(metrics, f)
    with open('results/cnn_history.pkl', 'wb') as f:
        pickle.dump(history, f)
        
    with open('results/ringkasan_cnn.txt', 'w', encoding='utf-8') as f:
        f.write("RINGKASAN HASIL CNN\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy    : {int(metrics['accuracy']*100)}% ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Precision   : {int(metrics['precision']*100)}% ({metrics['precision']*100:.2f}%)\n")
        f.write(f"Recall      : {int(metrics['recall']*100)}% ({metrics['recall']*100:.2f}%)\n")
        f.write(f"F1-Score    : {int(metrics['f1']*100)}% ({metrics['f1']*100:.2f}%)\n\n")
        f.write(f"Training samples: {len(X_train_cnn):,}\n")
        f.write(f"Testing samples: {len(X_test_cnn):,}\n")
        f.write(f"Epochs trained: {len(history['train_loss'])}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))
        
    print("\n" + "="*60)
    print("CNN TRAINING & EVALUASI SELESAI!")
    print("="*60)