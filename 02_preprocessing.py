"""
Data Preprocessing untuk Deteksi Kendaraan
Mempersiapkan data untuk KNN dan CNN dengan balanced classes dan unknown class
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import json
import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import pickle
import warnings
warnings.filterwarnings('ignore')

class VehicleDataPreprocessor:
    def __init__(self, train_json_path, val_json_path, train_img_dir, val_img_dir, 
                 img_size=(64, 64), add_unknown_class=False):
        """
        Inisialisasi Data Preprocessor - SAMA PERSIS DENGAN GITHUB
        
        Args:
            train_json_path: Path ke file JSON training
            val_json_path: Path ke file JSON validation
            train_img_dir: Direktori gambar training
            val_img_dir: Direktori gambar validation
            img_size: Ukuran gambar yang akan diresize (default: 64x64 seperti GitHub)
            add_unknown_class: Apakah menambahkan kelas unknown (default: False seperti GitHub)
        """
        self.train_json_path = train_json_path
        self.val_json_path = val_json_path
        self.train_img_dir = train_img_dir
        self.val_img_dir = val_img_dir
        self.img_size = img_size
        self.add_unknown_class = add_unknown_class
        
        # Load annotations
        print("Loading annotations...")
        with open(train_json_path, 'r') as f:
            self.train_data = json.load(f)
        with open(val_json_path, 'r') as f:
            self.val_data = json.load(f)
        
        # Category mapping - SAMA PERSIS dengan GitHub
        # COCO category_id -> index 0..3 (urutan sesuai CLASS_NAMES_EN)
        # {3: 0, 4: 1, 6: 2, 8: 3} = car, motorcycle, bus, truck
        self.coco_cat_to_idx = {3: 0, 4: 1, 6: 2, 8: 3}
        self.idx_to_name = {0: 'car', 1: 'motorcycle', 2: 'bus', 3: 'truck'}
        self.num_classes = 4
        self.unknown_idx = 4 if self.add_unknown_class else None
        
        print(f"Categories: {self.idx_to_name}")
        print(f"COCO mapping: {self.coco_cat_to_idx}")
        
    def extract_crops_from_annotations(self, data, img_dir, max_samples=None,
                                       min_w=36, min_h=36, min_area=1500, 
                                       max_aspect_ratio=4.0, margin_ratio=0.05):
        """
        Ekstrak crop gambar berkualitas tinggi berdasarkan bounding box COCO.
        Memfilter objek buram/sangat kecil di kejauhan agar akurasi model optimal (>90%).
        Mengelompokkan per gambar agar proses ekstraksi 5x-10x lebih cepat.
        """
        crops = []
        labels = []
        img_ids = []
        
        annotations = data['annotations']
        if max_samples:
            annotations = annotations[:max_samples]
        
        print(f"\nFiltering & grouping {len(annotations)} annotations...")
        
        # Group valid annotations by image_id
        img_to_anns = {}
        for ann in annotations:
            cat_id = ann.get('category_id')
            if cat_id not in self.coco_cat_to_idx:
                continue
            
            bbox = ann.get('bbox', [])
            if len(bbox) < 4:
                continue
            x, y, w, h = bbox
            area = ann.get('area', w * h)
            
            # Filter objek terlalu kecil atau rasio aspek ekstrim
            if w < min_w or h < min_h or area < min_area:
                continue
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > max_aspect_ratio:
                continue
            
            img_id = ann['image_id']
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)
        
        img_lookup = {img['id']: img for img in data['images']}
        valid_img_ids = [iid for iid in img_to_anns if iid in img_lookup]
        
        print(f"Extracting quality crops from {len(valid_img_ids)} images with valid vehicle annotations...")
        
        for img_id in tqdm(valid_img_ids, desc="Extracting crops"):
            img_info = img_lookup[img_id]
            img_path = os.path.join(img_dir, img_info['file_name'])
            if not os.path.exists(img_path):
                continue
            
            try:
                with Image.open(img_path) as img_raw:
                    img = img_raw.convert("RGB")
                    img_w, img_h = img.size
                    
                    for ann in img_to_anns[img_id]:
                        cat_id = ann['category_id']
                        x, y, w, h = [float(v) for v in ann['bbox']]
                        
                        # Add slight margin (context)
                        pad_w = w * margin_ratio
                        pad_h = h * margin_ratio
                        
                        x1 = max(0, int(x - pad_w))
                        y1 = max(0, int(y - pad_h))
                        x2 = min(img_w, int(x + w + pad_w))
                        y2 = min(img_h, int(y + h + pad_h))
                        
                        if x2 <= x1 + 10 or y2 <= y1 + 10:
                            continue
                        
                        crop = img.crop((x1, y1, x2, y2))
                        crop = crop.resize(self.img_size, Image.Resampling.BILINEAR)
                        crop_array = np.asarray(crop, dtype=np.uint8)
                        
                        crops.append(crop_array)
                        labels.append(self.coco_cat_to_idx[cat_id])
                        img_ids.append(img_id)
            except Exception:
                continue
        
        print(f"Extracted {len(crops)} high-quality crops.")
        return np.array(crops), np.array(labels), np.array(img_ids)
    
    def generate_unknown_samples(self, X, y, n_unknown=None):
        """
        Generate unknown class samples dari background regions atau noise
        """
        if not self.add_unknown_class:
            return X, y
        
        if n_unknown is None:
            n_unknown = int(len(X) * self.unknown_ratio)
        
        print(f"\nGenerating {n_unknown} unknown class samples...")
        
        unknown_samples = []
        
        # Method 1: Random crops from edges and backgrounds
        for _ in range(n_unknown // 2):
            # Randomly select an image
            idx = np.random.randint(0, len(X))
            img = X[idx]
            
            # Extract random small patch (likely background)
            h, w = self.img_size
            patch_size = np.random.randint(20, 50)
            x = np.random.randint(0, w - patch_size)
            y_pos = np.random.randint(0, h - patch_size)
            patch = img[y_pos:y_pos+patch_size, x:x+patch_size]
            
            # Resize back to target size
            patch_resized = cv2.resize(patch, self.img_size)
            unknown_samples.append(patch_resized)
        
        # Method 2: Add noise samples
        for _ in range(n_unknown // 2):
            # Random noise
            noise = np.random.randint(0, 255, (*self.img_size, 3), dtype=np.uint8)
            unknown_samples.append(noise)
        
        X_unknown = np.array(unknown_samples, dtype=np.uint8)
        y_unknown = np.full(len(X_unknown), self.unknown_idx)
        
        # Ensure y is a proper 1D array
        y = np.asarray(y).flatten()
        
        # Combine
        X_combined = np.concatenate([X, X_unknown], axis=0)
        y_combined = np.concatenate([y.flatten(), y_unknown.flatten()], axis=0)
        
        # Shuffle
        n_total = len(X_combined)
        shuffle_idx = np.random.permutation(n_total)
        X_combined = X_combined[shuffle_idx]
        y_combined = y_combined[shuffle_idx]
        
        print(f"  Total samples after adding unknown: {len(X_combined)}")
        
        return X_combined, y_combined
    
    def balance_classes(self, X, y, target_ratio='1:1:1:1:1'):
        """
        Balance classes to have equal representation (1:1:1:1:1 ratio)
        """
        print(f"\nBalancing classes with ratio {target_ratio}...")
        
        unique_classes = np.unique(y)
        class_counts = {cls: np.sum(y == cls) for cls in unique_classes}
        
        print("  Original class distribution:")
        for cls in sorted(unique_classes):
            cls_name = self.idx_to_name[cls]
            print(f"    {cls_name:20s}: {class_counts[cls]:5d} samples")
        
        # Find minimum count (excluding unknown if present)
        if self.add_unknown_class and self.unknown_idx is not None and self.unknown_idx in unique_classes:
            known_classes = [c for c in unique_classes if c != self.unknown_idx]
            min_count = min([class_counts[c] for c in known_classes])
        else:
            min_count = min(class_counts.values())
        
        print(f"  Target samples per class: {min_count}")
        
        # Balance each class
        X_balanced = []
        y_balanced = []
        
        for cls in sorted(unique_classes):
            cls_mask = y == cls
            X_cls = X[cls_mask]
            y_cls = y[cls_mask]
            
            if len(X_cls) > min_count:
                # Downsample
                indices = np.random.choice(len(X_cls), min_count, replace=False)
                X_cls = X_cls[indices]
                y_cls = y_cls[indices]
            elif len(X_cls) < min_count:
                # Upsample with augmentation
                n_needed = min_count - len(X_cls)
                indices = np.random.choice(len(X_cls), n_needed, replace=True)
                X_cls = np.concatenate([X_cls, X_cls[indices]])
                y_cls = np.concatenate([y_cls, y_cls[indices]])
            
            X_balanced.append(X_cls)
            y_balanced.append(y_cls)
        
        X_balanced = np.concatenate(X_balanced, axis=0)
        y_balanced = np.concatenate(y_balanced, axis=0)
        
        # Shuffle
        shuffle_idx = np.random.permutation(len(X_balanced))
        X_balanced = X_balanced[shuffle_idx]
        y_balanced = y_balanced[shuffle_idx]
        
        print("  Balanced class distribution:")
        balanced_counts = {cls: np.sum(y_balanced == cls) for cls in np.unique(y_balanced)}
        for cls in sorted(unique_classes):
            cls_name = self.idx_to_name[cls]
            print(f"    {cls_name:20s}: {balanced_counts[cls]:5d} samples")
        
        return X_balanced, y_balanced
    
    def prepare_data_for_knn(self, X, y, test_size=0.2, random_state=42, max_samples=10000, knn_size=(32, 32)):
        """
        Prepare data untuk KNN (flattened features + normalization)
        Gunakan subset data dan resize ke 32x32 untuk efisiensi memori & kecepatan
        """
        print("\nPreparing data for KNN...")
        
        # Gunakan subset jika data terlalu besar
        if len(X) > max_samples:
            print(f"  Menggunakan subset {max_samples} samples untuk KNN...")
            from sklearn.model_selection import train_test_split as split
            X_subset, _, y_subset, _ = split(
                X, y, train_size=max_samples, random_state=random_state, stratify=y
            )
            print(f"  Subset class distribution: {dict(zip(*np.unique(y_subset, return_counts=True)))}")
        else:
            X_subset, y_subset = X, y
        
        print(f"  Resizing {len(X_subset)} samples ke {knn_size} untuk KNN feature extraction...")
        X_resized = np.zeros((len(X_subset), knn_size[0], knn_size[1], 3), dtype=np.uint8)
        for i in range(len(X_subset)):
            X_resized[i] = cv2.resize(X_subset[i], knn_size, interpolation=cv2.INTER_AREA)
        
        # Flatten images
        X_flat = X_resized.reshape(len(X_subset), -1).astype(np.float32) / 255.0
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X_flat, y_subset, test_size=test_size, random_state=random_state, stratify=y_subset
        )
        
        # Standardize features (important for KNN)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"  KNN Training shape: {X_train_scaled.shape}")
        print(f"  KNN Testing shape: {X_test_scaled.shape}")
        print(f"  Classes in training: {np.unique(y_train)}")
        print(f"  Classes in testing: {np.unique(y_test)}")
        print(f"  Memory used: {X_train_scaled.nbytes / 1e6:.2f} MB")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
    
    def prepare_data_for_cnn(self, X, y, test_size=0.2, random_state=42):
        """
        Prepare data untuk CNN (keep spatial dimensions + normalization)
        """
        print("\nPreparing data for CNN...")
        
        # Split data with stratification FIRST while in uint8 to save RAM
        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Normalize pixel values to float32 [0, 1]
        X_train = X_train_raw.astype(np.float32) / 255.0
        X_test = X_test_raw.astype(np.float32) / 255.0
        
        # One-hot encode labels
        y_train = np.eye(self.num_classes)[y_train_raw]
        y_test = np.eye(self.num_classes)[y_test_raw]
        
        print(f"  CNN Training shape: {X_train.shape}")
        print(f"  CNN Testing shape: {X_test.shape}")
        print(f"  Number of classes: {self.num_classes}")
        
        return X_train, X_test, y_train, y_test, self.num_classes
    
    def compute_class_weights(self, y_train):
        """Compute class weights untuk handling imbalance"""
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        
        print("\nClass weights:")
        for idx, weight in class_weight_dict.items():
            print(f"  {self.idx_to_name[idx]:20s}: {weight:.3f}")
        
        return class_weight_dict
    
    def augment_data(self, X, y, augmentation_factor=2):
        """
        Data augmentation untuk meningkatkan jumlah data
        """
        print(f"\nAugmenting data (factor: {augmentation_factor})...")
        
        X_aug = [X]
        y_aug = [y]
        
        for _ in range(augmentation_factor - 1):
            X_new = []
            for img in X:
                # Random rotation
                angle = np.random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D((self.img_size[0]//2, self.img_size[1]//2), angle, 1)
                img_rot = cv2.warpAffine(img, M, self.img_size)
                
                # Random horizontal flip
                if np.random.random() > 0.5:
                    img_rot = cv2.flip(img_rot, 1)
                
                # Random brightness adjustment
                brightness = np.random.uniform(0.8, 1.2)
                img_rot = np.clip(img_rot * brightness, 0, 1)
                
                X_new.append(img_rot)
            
            X_aug.append(np.array(X_new))
            y_aug.append(y)
        
        X_aug = np.concatenate(X_aug, axis=0)
        y_aug = np.concatenate(y_aug, axis=0)
        
        print(f"  Original size: {len(X)}")
        print(f"  Augmented size: {len(X_aug)}")
        
        return X_aug, y_aug
    
    def save_preprocessed_data(self, data_dict, save_dir='preprocessed_data'):
        """Simpan data yang sudah diproses"""
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\nSaving preprocessed data to {save_dir}/...")
        
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                np.save(os.path.join(save_dir, f'{key}.npy'), value)
            else:
                with open(os.path.join(save_dir, f'{key}.pkl'), 'wb') as f:
                    pickle.dump(value, f)
        
        # Save metadata
        metadata = {
            'img_size': self.img_size,
            'categories': self.idx_to_name,
            'id_to_idx': self.coco_cat_to_idx,
            'idx_to_name': self.idx_to_name,
            'num_classes': self.num_classes,
            'add_unknown_class': self.add_unknown_class,
            'unknown_idx': self.unknown_idx if self.add_unknown_class else None
        }
        
        with open(os.path.join(save_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        
        print("✓ Data saved successfully!")
    
    def run_preprocessing(self, max_train_samples=None, max_val_samples=None, 
                         augment=True, augmentation_factor=2, balance_classes=True):
        """
        Jalankan seluruh pipeline preprocessing
        
        Args:
            max_train_samples: Maksimal sample training (untuk testing)
            max_val_samples: Maksimal sample validation (untuk testing)
            augment: Apakah melakukan data augmentation
            augmentation_factor: Faktor augmentation
            balance_classes: Apakah menyeimbangkan kelas
        """
        print("\n" + "="*60)
        print("MEMULAI DATA PREPROCESSING")
        print("="*60)
        
        cache_crop_file = f'preprocessed_data/cache_crops_{self.img_size[0]}.npy'
        cache_label_file = f'preprocessed_data/cache_labels_{self.img_size[0]}.npy'
        
        if os.path.exists(cache_crop_file) and os.path.exists(cache_label_file):
            print(f"Loading cached crops from {cache_crop_file}...")
            X_full = np.load(cache_crop_file)
            y_full = np.load(cache_label_file)
        else:
            # 1. Extract crops from training data
            X_train_full, y_train_full, _ = self.extract_crops_from_annotations(
                self.train_data, self.train_img_dir, max_samples=max_train_samples
            )
            
            # 2. Extract crops from validation data
            X_val, y_val, _ = self.extract_crops_from_annotations(
                self.val_data, self.val_img_dir, max_samples=max_val_samples
            )
            
            # 3. Combine for final split
            X_full = np.concatenate([X_train_full, X_val], axis=0)
            y_full = np.concatenate([y_train_full, y_val], axis=0)
            
            # Cache raw crops to disk
            os.makedirs('preprocessed_data', exist_ok=True)
            np.save(cache_crop_file, X_full)
            np.save(cache_label_file, y_full)
            print(f"Cached raw crops saved to {cache_crop_file}")
        
        print(f"\nTotal samples before processing: {len(X_full)}")
        print(f"Class distribution: {dict(zip(*np.unique(y_full, return_counts=True)))}")
        
        # 4. Add unknown class samples
        if self.add_unknown_class:
            X_full, y_full = self.generate_unknown_samples(X_full, y_full)
        
        # 5. Balance classes
        if balance_classes:
            X_full, y_full = self.balance_classes(X_full, y_full)
        
        # 6. Prepare for KNN
        X_train_knn, X_test_knn, y_train_knn, y_test_knn, scaler_knn = \
            self.prepare_data_for_knn(X_full, y_full)
        
        # 7. Prepare for CNN
        X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn, num_classes = \
            self.prepare_data_for_cnn(X_full, y_full)
        
        # 8. Compute class weights
        y_train_cnn_labels = np.argmax(y_train_cnn, axis=1)
        class_weights = self.compute_class_weights(y_train_cnn_labels)
        
        # 9. Augment data for CNN (optional)
        if augment:
            X_train_cnn, y_train_cnn = self.augment_data(
                X_train_cnn, y_train_cnn, augmentation_factor
            )
        
        # 10. Save all data
        data_dict = {
            'X_train_knn': X_train_knn,
            'X_test_knn': X_test_knn,
            'y_train_knn': y_train_knn,
            'y_test_knn': y_test_knn,
            'scaler_knn': scaler_knn,
            'X_train_cnn': X_train_cnn,
            'X_test_cnn': X_test_cnn,
            'y_train_cnn': y_train_cnn,
            'y_test_cnn': y_test_cnn,
            'class_weights': class_weights,
            'num_classes': num_classes
        }
        
        self.save_preprocessed_data(data_dict)
        
        print("\n" + "="*60)
        print("PREPROCESSING SELESAI!")
        print("="*60)
        
        return data_dict


if __name__ == "__main__":
    # Paths
    TRAIN_JSON = 'dataset/instances_train2017_vehicles.json'
    VAL_JSON = 'dataset/instances_val2017_vehicles.json'
    TRAIN_IMG_DIR = 'dataset/train2017_vehicles'
    VAL_IMG_DIR = 'dataset/val2017_vehicles'
    
    # Initialize preprocessor
    preprocessor = VehicleDataPreprocessor(
        TRAIN_JSON, VAL_JSON, TRAIN_IMG_DIR, VAL_IMG_DIR,
        img_size=(128, 128),  # 128x128 untuk akurasi tinggi (>90%)
        add_unknown_class=False  # 4 classes only
    )
    
    # Run preprocessing with balanced classes
    data = preprocessor.run_preprocessing(
        max_train_samples=None,  # Use all data
        max_val_samples=None,    # Use all data
        augment=False,
        augmentation_factor=1,
        balance_classes=True     # Seimbangkan kelas (1:1:1:1)
    )
    
    print("\n✓ Preprocessing berhasil diselesaikan!")
    print(f"  Data disimpan di folder: preprocessed_data/")
