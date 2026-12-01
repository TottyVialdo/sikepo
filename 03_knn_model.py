"""
KNN Model untuk Deteksi Kendaraan
Dengan Hyperparameter Tuning, Evaluasi, dan Unknown Class Handling
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_auc_score, classification_report)
from sklearn.preprocessing import StandardScaler
import pickle
import os
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class KNNVehicleClassifier:
    def __init__(self, idx_to_name, unknown_threshold=0.3):
        """
        Inisialisasi KNN Classifier
        
        Args:
            idx_to_name: Dictionary mapping index ke nama kelas
            unknown_threshold: Threshold untuk mendeteksi unknown class (jarak minimum)
        """
        self.idx_to_name = idx_to_name
        self.class_names = [idx_to_name[i] for i in range(len(idx_to_name))]
        self.num_classes = len(self.class_names)
        self.unknown_threshold = unknown_threshold
        self.model = None
        self.best_params_ = None
        self.scaler = None
        
    def hyperparameter_tuning(self, X_train, y_train, cv=3, n_jobs=-1):
        """
        Hyperparameter tuning untuk KNN
        """
        print("\n" + "="*60)
        print("HYPERPARAMETER TUNING - KNN")
        print("="*60)
        
        # Define parameter grid
        param_grid = {
            'n_neighbors': [3, 5, 7],
            'weights': ['distance', 'uniform'],
            'metric': ['euclidean', 'manhattan'],
            'algorithm': ['auto']
        }
        
        print("\nParameter grid:")
        for param, values in param_grid.items():
            print(f"  {param}: {values}")
        
        print(f"\nMelakukan Grid Search dengan {cv}-fold CV...")
        print("Menggunakan parallel processing untuk speed-up...")
        
        start_time = time.time()
        
        # Grid Search with optimized settings
        knn = KNeighborsClassifier()
        grid_search = GridSearchCV(
            knn, param_grid, cv=cv, scoring='f1_weighted', 
            n_jobs=-1, verbose=1, return_train_score=True
        )
        
        grid_search.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        
        print(f"\n✓ Grid Search selesai dalam {elapsed_time:.2f} detik")
        print(f"✓ Best parameters: {grid_search.best_params_}")
        print(f"✓ Best cross-validation score (F1-weighted): {grid_search.best_score_:.4f}")
        
        # Store results
        self.best_params_ = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        # Create results DataFrame
        results_df = pd.DataFrame(grid_search.cv_results_)
        results_df = results_df.sort_values('rank_test_score')
        
        return self.model, results_df
    
    def train(self, X_train, y_train, n_neighbors=3, weights='distance', 
              metric='euclidean', p=2, max_train_samples=12000):
        """
        Training KNN dengan parameter tertentu
        
        Args:
            max_train_samples: Maximum training samples (stratifed subset) untuk speed
        """
        print("\n" + "="*60)
        print("TRAINING KNN")
        print("="*60)
        
        # Convert one-hot to class indices if needed
        if hasattr(y_train, 'ndim') and y_train.ndim > 1 and y_train.shape[1] > 1:
            y_train = np.argmax(y_train, axis=1)
            
        # Stratified subset untuk KNN (seperti GitHub)
        if len(y_train) > max_train_samples:
            print(f"Melakukan stratified subset: {len(y_train):,} -> {max_train_samples:,} samples")
            from sklearn.model_selection import train_test_split
            idx_all = np.arange(len(y_train))
            idx_sub, _ = train_test_split(
                idx_all,
                train_size=max_train_samples,
                stratify=y_train,
                random_state=42
            )
            X_train = X_train[idx_sub]
            y_train = y_train[idx_sub]
            print(f"✓ Subset created: {len(y_train):,} samples")
        
        start_time = time.time()
        
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        
        print(f"✓ Model trained in {elapsed_time:.2f} seconds")
        print(f"  Parameters: n_neighbors={n_neighbors}, weights={weights}, metric={metric}")
        print(f"  Training samples: {len(y_train):,}")
        print(f"  Unknown threshold: {self.unknown_threshold}")
        
        return self.model
    
    def predict_with_unknown(self, X_test):
        """
        Predict dengan unknown class detection berdasarkan jarak ke neighbor
        """
        if self.model is None:
            raise ValueError("Model belum di-training!")
        
        # Get predictions and distances
        y_pred = self.model.predict(X_test)
        
        # If threshold is 0, disable unknown detection
        if self.unknown_threshold == 0.0:
            return y_pred, np.zeros(len(y_pred)), np.zeros(len(y_pred), dtype=bool)
        
        # Get distances to nearest neighbors
        distances, _ = self.model.kneighbors(X_test)
        
        # Calculate mean distance to k nearest neighbors
        mean_distances = np.mean(distances, axis=1)
        
        # Mark as unknown if distance is above threshold
        unknown_idx = self.num_classes - 1  # Assume unknown is last class
        is_unknown = mean_distances > self.unknown_threshold
        
        # Replace predictions with unknown class
        y_pred_with_unknown = y_pred.copy()
        y_pred_with_unknown[is_unknown] = unknown_idx
        
        return y_pred_with_unknown, mean_distances, is_unknown
    
    def evaluate(self, X_test, y_test):
        """
        Evaluasi model pada test set dengan unknown class handling
        """
        print("\n" + "="*60)
        print("EVALUASI MODEL - KNN")
        print("="*60)
        
        if self.model is None:
            raise ValueError("Model belum di-training!")
        
        # Convert one-hot to class indices (if needed)
        if hasattr(y_test, 'ndim') and y_test.ndim > 1 and y_test.shape[1] > 1:
            y_test = np.argmax(y_test, axis=1)
            
        # Predictions with unknown detection
        y_pred, distances, is_unknown = self.predict_with_unknown(X_test)
        
        # Calculate metrics (macro average)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Print results (format seperti GitHub)
        print("\n" + "-"*60)
        print("HASIL EVALUASI")
        print("-"*60)
        print(f"Accuracy    : {int(accuracy*100)}%")
        print(f"Precision   : {int(precision*100)}%")
        print(f"Recall      : {int(recall*100)}%")
        print(f"F1-Score    : {int(f1*100)}%")
        if self.unknown_threshold > 0:
            print(f"Unknown detected: {np.sum(is_unknown)}/{len(is_unknown)} ({np.sum(is_unknown)/len(is_unknown)*100:.1f}%)")
        print("-"*60)
        
        print("\nPer-Class Metrics:")
        print("-"*60)
        for i, class_name in enumerate(self.class_names):
            if i < len(precision_per_class):
                print(f"{class_name:20s}: P={int(precision_per_class[i]*100)}%, R={int(recall_per_class[i]*100)}%, F1={int(f1_per_class[i]*100)}%")
        print("-"*60)
        
        # Detailed classification report
        print("\nClassification Report:")
        print("-"*60)
        print(classification_report(y_test, y_pred, target_names=self.class_names, zero_division=0))
        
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
            'distances': distances,
            'is_unknown': is_unknown,
            'mean_distances': distances
        }
        
        return metrics
    
    def save_model(self, save_path='models/knn_model.pkl'):
        """Simpan model"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'best_params': self.best_params_,
                'class_names': self.class_names,
                'idx_to_name': self.idx_to_name,
                'unknown_threshold': self.unknown_threshold,
                'num_classes': self.num_classes
            }, f)
        
        print(f"\n✓ Model disimpan: {save_path}")
    
    def load_model(self, load_path='models/knn_model.pkl'):
        """Load model"""
        with open(load_path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.best_params_ = data['best_params']
            self.class_names = data['class_names']
            self.idx_to_name = data['idx_to_name']
            self.unknown_threshold = data.get('unknown_threshold', 0.3)
            self.num_classes = data.get('num_classes', len(self.class_names))
        
        print(f"✓ Model loaded: {load_path}")


def visualize_hyperparameter_tuning(results_df, save_path='output/03_knn_hyperparameter_tuning.png'):
    """Visualisasi hasil hyperparameter tuning"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Top models by test score
    n_top = min(20, len(results_df))
    top_n = results_df.head(n_top)
    axes[0, 0].plot(range(1, n_top + 1), top_n['mean_test_score'], marker='o', linewidth=2)
    axes[0, 0].set_title(f'Top {n_top} Models - Mean Test Score', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Rank')
    axes[0, 0].set_ylabel('F1-Score (Weighted)')
    axes[0, 0].grid(alpha=0.3)
    
    # 2. n_neighbors vs score
    df_plot = results_df.copy()
    n_neighbors_means = df_plot.groupby('param_n_neighbors')['mean_test_score'].mean()
    axes[0, 1].plot(n_neighbors_means.index, n_neighbors_means.values, marker='s', linewidth=2, color='coral')
    axes[0, 1].set_title('Performance vs n_neighbors', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('n_neighbors')
    axes[0, 1].set_ylabel('Mean Test Score')
    axes[0, 1].grid(alpha=0.3)
    
    # 3. Score distribution
    axes[1, 0].hist(results_df['mean_test_score'], bins=30, color='steelblue', edgecolor='black')
    axes[1, 0].axvline(results_df['mean_test_score'].max(), color='red', linestyle='--', 
                       label=f'Best: {results_df["mean_test_score"].max():.4f}')
    axes[1, 0].set_title('Distribution of Test Scores', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Mean Test Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # 4. Train vs Test score
    axes[1, 1].scatter(results_df['mean_train_score'], results_df['mean_test_score'], 
                       alpha=0.6, s=50, color='purple')
    axes[1, 1].plot([0, 1], [0, 1], 'r--', label='Perfect fit')
    axes[1, 1].set_title('Train Score vs Test Score', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Mean Train Score')
    axes[1, 1].set_ylabel('Mean Test Score')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.suptitle('KNN Hyperparameter Tuning Results', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Visualisasi tuning disimpan: {save_path}")
    plt.close()


def visualize_confusion_matrix(cm, class_names, save_path='output/04_knn_confusion_matrix.png'):
    """Visualisasi confusion matrix"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    # Plot
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    
    ax.set_title('Confusion Matrix - KNN (Normalized)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix disimpan: {save_path}")
    plt.close()
    
    # Also save non-normalized version
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title('Confusion Matrix - KNN (Counts)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path.replace('.png', '_counts.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix (counts) disimpan: {save_path.replace('.png', '_counts.png')}")
    plt.close()


def visualize_metrics_comparison(metrics, class_names, save_path='output/05_knn_metrics.png'):
    """Visualisasi perbandingan metrics"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Overall metrics
    overall_metrics = {
        'Accuracy': metrics['accuracy'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1-Score': metrics['f1']
    }
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    bars = axes[0].bar(overall_metrics.keys(), overall_metrics.values(), color=colors, edgecolor='black')
    axes[0].set_title('KNN - Overall Metrics', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score')
    axes[0].set_ylim([0, 1])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Per-class metrics
    x = np.arange(len(metrics['precision_per_class']))
    width = 0.25
    
    axes[1].bar(x - width, metrics['precision_per_class'], width, label='Precision', color='#3498db')
    axes[1].bar(x, metrics['recall_per_class'], width, label='Recall', color='#e74c3c')
    axes[1].bar(x + width, metrics['f1_per_class'], width, label='F1-Score', color='#2ecc71')
    
    axes[1].set_title('KNN - Per-Class Metrics', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Score')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([name.replace('_', '\n') for name in class_names], rotation=0)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Metrics comparison disimpan: {save_path}")
    plt.close()


if __name__ == "__main__":
    print("Loading preprocessed data...")
    
    # Load data
    X_train_knn = np.load('preprocessed_data/X_train_knn.npy')
    X_test_knn = np.load('preprocessed_data/X_test_knn.npy')
    y_train_knn = np.load('preprocessed_data/y_train_knn.npy')
    y_test_knn = np.load('preprocessed_data/y_test_knn.npy')
    
    with open('preprocessed_data/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    idx_to_name = metadata['idx_to_name']
    
    print(f"Training data shape: {X_train_knn.shape}")
    print(f"Testing data shape: {X_test_knn.shape}")
    print(f"Number of classes: {len(idx_to_name)}")
    print(f"Classes: {list(idx_to_name.values())}")
    
    # Initialize classifier with NO unknown detection for testing
    knn_clf = KNNVehicleClassifier(idx_to_name, unknown_threshold=0.0)
    
    # Train with K=3 seperti GitHub untuk akurasi lebih tinggi
    print("Training KNN with K=3 (best practice from GitHub)...")
    knn_clf.train(X_train_knn, y_train_knn, n_neighbors=3, weights='distance', metric='euclidean')
    
    # Evaluate
    metrics = knn_clf.evaluate(X_test_knn, y_test_knn)
    
    # Visualizations
    visualize_confusion_matrix(metrics['confusion_matrix'], knn_clf.class_names)
    visualize_metrics_comparison(metrics, knn_clf.class_names)
    
    # Save model
    knn_clf.save_model()
    
    # Save metrics
    os.makedirs('results', exist_ok=True)
    with open('results/knn_metrics.pkl', 'wb') as f:
        pickle.dump(metrics, f)
    
    # Save summary untuk laporan (format seperti GitHub)
    print("\nMenyimpan ringkasan hasil...")
    with open('results/ringkasan_knn.txt', 'w', encoding='utf-8') as f:
        f.write("RINGKASAN HASIL KNN\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy    : {int(metrics['accuracy']*100)}%\n")
        f.write(f"Precision   : {int(metrics['precision']*100)}%\n")
        f.write(f"Recall      : {int(metrics['recall']*100)}%\n")
        f.write(f"F1-Score    : {int(metrics['f1']*100)}%\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))
    
    print("\n" + "="*60)
    print("KNN TRAINING & EVALUASI SELESAI!")
    print("="*60)
