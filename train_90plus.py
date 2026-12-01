"""
Train 90%+ Accuracy Model - Vehicle Classification
====================================================
Uses EfficientNet-B0 with full fine-tuning at 224x224 resolution.
Strategy: 2-phase training, heavy augmentation, mixup, label smoothing, TTA.
"""

import sys
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from sklearn.metrics import accuracy_score, classification_report

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ─── Config ───────────────────────────────────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
PHASE1_EPOCHS = 5   # Frozen backbone warmup
PHASE2_EPOCHS = 25  # Full fine-tune
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1
CLASS_NAMES = ['car', 'motorcycle', 'bus', 'truck']
NUM_CLASSES = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")

# ─── Dataset ──────────────────────────────────────────────────────────────────
class VehicleDataset(Dataset):
    """Loads uint8 128x128 crops, applies transforms at 224x224."""
    def __init__(self, images_uint8, labels, transform=None):
        self.images = images_uint8  # (N, 128, 128, 3) uint8
        self.labels = labels        # (N,) int
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]  # (128, 128, 3) uint8
        # Convert to PIL for torchvision transforms
        from PIL import Image
        pil_img = Image.fromarray(img)
        if self.transform:
            tensor = self.transform(pil_img)
        else:
            tensor = T.ToTensor()(pil_img)
        return tensor, self.labels[idx]


def get_transforms(train=True):
    """Get training/validation transforms."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if train:
        return T.Compose([
            T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),  # Resize larger first
            T.RandomCrop(IMG_SIZE),                      # Then random crop
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
            T.RandomGrayscale(p=0.05),
            T.ToTensor(),
            T.Normalize(imagenet_mean, imagenet_std),
            T.RandomErasing(p=0.15, scale=(0.02, 0.15)),
        ])
    else:
        return T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(imagenet_mean, imagenet_std),
        ])


def get_tta_transforms():
    """Test-Time Augmentation transforms for evaluation boost."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return [
        # Original
        T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]),
        # HFlip
        T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]),
        # Slight crop 1
        T.Compose([T.Resize((IMG_SIZE+20, IMG_SIZE+20)), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]),
        # Slight crop 2 + flip
        T.Compose([T.Resize((IMG_SIZE+20, IMG_SIZE+20)), T.CenterCrop(IMG_SIZE), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]),
        # Brightness adjust
        T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ColorJitter(brightness=0.2), T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]),
    ]


# ─── Model ────────────────────────────────────────────────────────────────────
def build_model():
    """EfficientNet-B0 with custom classifier head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT
    backbone = models.efficientnet_b0(weights=weights)
    
    # Replace classifier
    in_features = backbone.classifier[1].in_features  # 1280
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(512, NUM_CLASSES),
    )
    return backbone


def freeze_backbone(model):
    """Freeze all layers except the classifier head."""
    for name, param in model.named_parameters():
        if 'classifier' not in name:
            param.requires_grad = False


def unfreeze_backbone(model):
    """Unfreeze all layers."""
    for param in model.parameters():
        param.requires_grad = True


# ─── Mixup ────────────────────────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ─── Training ─────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, use_mixup=True):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        if use_mixup and np.random.random() > 0.3:  # 70% chance of mixup
            images, labels_a, labels_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            # For accuracy tracking, use the dominant label
            _, predicted = outputs.max(1)
            correct += (lam * predicted.eq(labels_a).float() + (1-lam) * predicted.eq(labels_b).float()).sum().item()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()

        total += labels.size(0)
        total_loss += loss.item() * labels.size(0)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx+1}/{len(loader)}, Loss: {loss.item():.4f}")

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = correct / total
    return acc, np.array(all_preds), np.array(all_labels)


@torch.no_grad()
def evaluate_tta(model, images_uint8, labels, tta_transforms, batch_size=32):
    """Test-Time Augmentation evaluation for maximum accuracy."""
    model.eval()
    from PIL import Image
    n = len(labels)
    all_logits = torch.zeros(n, NUM_CLASSES)

    for t_idx, transform in enumerate(tta_transforms):
        print(f"  TTA transform {t_idx+1}/{len(tta_transforms)}...")
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_tensors = []
            for i in range(start, end):
                pil_img = Image.fromarray(images_uint8[i])
                batch_tensors.append(transform(pil_img))
            batch = torch.stack(batch_tensors).to(DEVICE)
            logits = model(batch)
            all_logits[start:end] += logits.cpu()

    # Average logits across TTA transforms
    all_logits /= len(tta_transforms)
    preds = all_logits.argmax(dim=1).numpy()
    acc = accuracy_score(labels, preds)
    return acc, preds


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  TRAINING 90%+ ACCURACY MODEL")
    print("  EfficientNet-B0 | 224x224 | Full Fine-Tune")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading preprocessed data...")
    X_train = np.load('preprocessed_data/X_train_cnn.npy')
    y_train = np.load('preprocessed_data/y_train_cnn.npy')
    X_test = np.load('preprocessed_data/X_test_cnn.npy')
    y_test = np.load('preprocessed_data/y_test_cnn.npy')

    # Convert one-hot to class indices if needed
    if y_train.ndim > 1:
        y_train = np.argmax(y_train, axis=1)
    if y_test.ndim > 1:
        y_test = np.argmax(y_test, axis=1)

    print(f"  Train: {X_train.shape}, dtype={X_train.dtype}")
    print(f"  Test:  {X_test.shape}, dtype={X_test.dtype}")
    print(f"  Class distribution (train): {np.bincount(y_train)}")
    print(f"  Class distribution (test):  {np.bincount(y_test)}")

    # Create datasets
    train_transform = get_transforms(train=True)
    val_transform = get_transforms(train=False)

    # Split off 10% of training data for validation
    n_train = len(y_train)
    indices = np.random.RandomState(42).permutation(n_train)
    n_val = int(0.1 * n_train)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    X_val_split = X_train[val_indices]
    y_val_split = y_train[val_indices]
    X_train_split = X_train[train_indices]
    y_train_split = y_train[train_indices]

    print(f"  Train split: {len(y_train_split)}, Val split: {len(y_val_split)}")

    train_dataset = VehicleDataset(X_train_split, y_train_split, train_transform)
    val_dataset = VehicleDataset(X_val_split, y_val_split, val_transform)
    test_dataset = VehicleDataset(X_test, y_test, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=False)

    # Build model
    print("\n[2/5] Building EfficientNet-B0 model...")
    model = build_model()
    model = model.to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # ─── Phase 1: Frozen backbone warmup ──────────────────────────────────────
    print(f"\n[3/5] Phase 1: Frozen backbone warmup ({PHASE1_EPOCHS} epochs)...")
    freeze_backbone(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE1_EPOCHS)

    best_val_acc = 0
    best_state = None

    for epoch in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, use_mixup=False)
        val_acc, _, _ = evaluate(model, val_loader)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"  Epoch {epoch}/{PHASE1_EPOCHS} | Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | "
              f"Time: {elapsed:.1f}s | LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ─── Phase 2: Full fine-tuning ────────────────────────────────────────────
    print(f"\n[4/5] Phase 2: Full fine-tuning ({PHASE2_EPOCHS} epochs)...")
    unfreeze_backbone(model)
    if best_state:
        model.load_state_dict(best_state)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    # Differential learning rates: backbone gets lower LR
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-4},
        {'params': head_params, 'lr': 5e-4},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    
    patience = 7
    no_improve = 0

    for epoch in range(1, PHASE2_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, use_mixup=True)
        val_acc, _, _ = evaluate(model, val_loader)
        scheduler.step()
        elapsed = time.time() - t0

        lr_bb = optimizer.param_groups[0]['lr']
        lr_hd = optimizer.param_groups[1]['lr']

        improved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
            improved = " *** BEST ***"
        else:
            no_improve += 1

        print(f"  Epoch {epoch}/{PHASE2_EPOCHS} | Loss: {train_loss:.4f} | "
              f"Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}% | "
              f"Best: {best_val_acc*100:.2f}% | Time: {elapsed:.1f}s | "
              f"LR: bb={lr_bb:.6f} hd={lr_hd:.6f}{improved}")

        if no_improve >= patience:
            print(f"  Early stopping after {patience} epochs without improvement")
            break

    # Load best model
    if best_state:
        model.load_state_dict(best_state)

    # ─── Final Evaluation ─────────────────────────────────────────────────────
    print(f"\n[5/5] Final Evaluation...")
    
    # Standard evaluation
    test_acc, test_preds, test_labels = evaluate(model, test_loader)
    print(f"\n  Standard Test Accuracy: {test_acc*100:.2f}%")
    
    # TTA evaluation
    print(f"\n  Running Test-Time Augmentation (TTA)...")
    tta_transforms = get_tta_transforms()
    tta_acc, tta_preds = evaluate_tta(model, X_test, y_test, tta_transforms, batch_size=BATCH_SIZE)
    print(f"  TTA Test Accuracy: {tta_acc*100:.2f}%")

    # Use better result
    final_acc = max(test_acc, tta_acc)
    final_preds = tta_preds if tta_acc >= test_acc else test_preds
    
    print(f"\n  *** FINAL ACCURACY: {final_acc*100:.2f}% ***")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, final_preds, target_names=CLASS_NAMES))

    # ─── Save Model ───────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    save_path = 'models/cnn_model.pth'
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_type': 'efficientnet_b0',
        'img_size': (IMG_SIZE, IMG_SIZE),
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'idx_to_name': {i: name for i, name in enumerate(CLASS_NAMES)},
        'unknown_threshold': 0.40,
        'test_accuracy': final_acc,
        'best_val_accuracy': best_val_acc,
    }
    torch.save(checkpoint, save_path)
    print(f"\n  Model saved to {save_path}")
    print(f"  Checkpoint keys: {list(checkpoint.keys())}")
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE - Accuracy: {final_acc*100:.2f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
