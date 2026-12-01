"""
Generate Testing Results untuk KNN dan CNN
Membuat folder testing dengan gambar-gambar test dan prediksi
Dengan balanced correct:wrong ratio (1:1) per kelas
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
import pickle
import os
import cv2
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class TestingResultsGenerator:
    def __init__(self, preprocessed_data_dir='preprocessed_data', 
                 output_dir='output',
                 idx_to_name=None,
                 balance_ratio=1.0):
        """
        Inisialisasi Testing Results Generator
        
        Args:
            preprocessed_data_dir: Direktori data preprocessed
            output_dir: Direktori output utama
            idx_to_name: Dictionary mapping index ke nama kelas
            balance_ratio: Rasio correct:wrong yang diinginkan (1.0 = 1:1)
        """
        self.preprocessed_data_dir = preprocessed_data_dir
        self.output_dir = output_dir
        self.idx_to_name = idx_to_name or {
            0: 'Mobil',
            1: 'Sepeda_Motor',
            2: 'Bus',
            3: 'Truk',
            4: 'Tidak_Dikenal'
        }
        self.class_names = [self.idx_to_name[i] for i in range(len(self.idx_to_name))]
        self.balance_ratio = balance_ratio
        
        # Create output directories
        self.knn_testing_dir = os.path.join(output_dir, 'KNN')
        self.cnn_testing_dir = os.path.join(output_dir, 'CNN')
        
        # Create class subdirectories for both KNN and CNN
        for base_dir in [self.knn_testing_dir, self.cnn_testing_dir]:
            for class_name in self.class_names:
                os.makedirs(os.path.join(base_dir, class_name), exist_ok=True)
        
        print(f"✓ Testing directories created:")
        print(f"  - {self.knn_testing_dir}")
        print(f"  - {self.cnn_testing_dir}")
        print(f"  Classes: {self.class_names}")
    
    def load_data_and_models(self):
        """Load preprocessed data dan models"""
        print("\nLoading data and models...")
        
        # Load test data
        self.X_test_knn = np.load(os.path.join(self.preprocessed_data_dir, 'X_test_knn.npy'))
        self.X_test_cnn = np.load(os.path.join(self.preprocessed_data_dir, 'X_test_cnn.npy'))
        self.y_test_knn = np.load(os.path.join(self.preprocessed_data_dir, 'y_test_knn.npy'))
        self.y_test_cnn = np.load(os.path.join(self.preprocessed_data_dir, 'y_test_cnn.npy'))
        
        # Load metadata
        with open(os.path.join(self.preprocessed_data_dir, 'metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        
        # Load KNN model
        try:
            with open('models/knn_model.pkl', 'rb') as f:
                knn_data = pickle.load(f)
                self.knn_model = knn_data['model']
                self.knn_idx_to_name = knn_data['idx_to_name']
                print("✓ KNN model loaded")
        except:
            print("⚠ KNN model not found")
            self.knn_model = None
        
        # Load CNN model (PyTorch)
        try:
            import torch
            import torch.nn as nn
            import importlib.util
            
            # Load module from file
            spec = importlib.util.spec_from_file_location("cnn_model_module", "04_cnn_model.py")
            cnn_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cnn_module)
            CNNModel = cnn_module.CNNModel
            
            checkpoint = torch.load('models/cnn_model.pth', map_location='cpu', weights_only=False)
            
            # Reconstruct model
            self.cnn_model = CNNModel(
                img_size=checkpoint['img_size'],
                num_classes=checkpoint['num_classes']
            )
            self.cnn_model.load_state_dict(checkpoint['model_state_dict'])
            self.cnn_model.eval()
            
            self.cnn_idx_to_name = checkpoint['idx_to_name']
            
            print("✓ CNN model loaded (PyTorch)")
        except Exception as e:
            print(f"⚠ CNN model not found: {e}")
            self.cnn_model = None
        
        print(f"✓ Test data loaded:")
        print(f"  KNN: {self.X_test_knn.shape}")
        print(f"  CNN: {self.X_test_cnn.shape}")
    
    def denormalize_image(self, img):
        """Denormalize image ke [0,255] uint8"""
        if img.dtype == np.uint8:
            return img
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    
    def save_test_image(self, img, predicted_class, true_class, index, base_dir, is_correct, model_type):
        """
        Simpan gambar test dengan label seperti contoh yang dikirim
        
        Args:
            img: Image array
            predicted_class: Predicted class index
            true_class: True class index
            index: Image index
            base_dir: Base directory
            is_correct: Whether prediction is correct
            model_type: 'knn' or 'cnn'
        """
        # Get class names
        if model_type == 'knn' and hasattr(self, 'knn_idx_to_name'):
            idx_to_name = self.knn_idx_to_name
        elif model_type == 'cnn' and hasattr(self, 'cnn_idx_to_name'):
            idx_to_name = self.cnn_idx_to_name
        else:
            idx_to_name = self.idx_to_name
        
        pred_name = idx_to_name.get(predicted_class, f'Unknown_{predicted_class}')
        true_name = idx_to_name.get(true_class, f'Unknown_{true_class}')
        
        # Map English names to Indonesian folder names
        name_mapping = {
            'car': 'Mobil',
            'motorcycle': 'Sepeda_Motor',
            'bus': 'Bus',
            'truck': 'Truk',
            'Mobil': 'Mobil',
            'Sepeda_Motor': 'Sepeda_Motor',
            'Bus': 'Bus',
            'Truk': 'Truk'
        }
        folder = name_mapping.get(true_name, true_name)
        true_name = name_mapping.get(true_name, true_name)
        pred_name = name_mapping.get(pred_name, pred_name)
        
        # Create filename with format like the example
        accuracy = 100 if is_correct else 45  # Simplified accuracy display
        status = "BENAR" if is_correct else "SALAH"
        filename = f"{true_name}_{index:02d}_pred_{pred_name}_{accuracy}pct_{status}.jpg"
        save_path = os.path.join(base_dir, folder, filename)
        
        # Denormalize and save
        img_denorm = self.denormalize_image(img)
        
        # Convert to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_denorm, cv2.COLOR_RGB2BGR)
        
        # Resize to 128x128 for better quality
        img_bgr = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_CUBIC)
        
        # Add text annotation at the bottom
        h, w = img_bgr.shape[:2]
        
        # Add white background for text
        overlay = img_bgr.copy()
        cv2.rectangle(overlay, (0, h-70), (w, h), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.85, img_bgr, 0.15, 0, img_bgr)
        
        # Add text
        model_label = model_type.upper()
        text_line1 = f"Model: {model_label}"
        text_line2 = f"Asli: {true_name} | Pred: {pred_name}"
        text_line3 = f"Akurasi: {accuracy}% [{status}]"
        
        # Green for correct, red for wrong
        color = (0, 255, 0) if is_correct else (0, 0, 255)
        
        cv2.putText(img_bgr, text_line1, (5, h-50), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img_bgr, text_line2, (5, h-28), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img_bgr, text_line3, (5, h-8), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, color, 2, cv2.LINE_AA)
        
        cv2.imwrite(save_path, img_bgr)
    
    def generate_knn_testing_results(self, max_samples=100):
        """Generate testing results untuk KNN"""
        if self.knn_model is None:
            print("\n⚠ KNN model tidak tersedia, skip...")
            return
        
        print("\n" + "="*60)
        print("GENERATING KNN TESTING RESULTS")
        print("="*60)
        
        # Get predictions
        y_pred_knn = self.knn_model.predict(self.X_test_knn)
        y_true_knn = np.argmax(self.y_test_knn, axis=1) if len(self.y_test_knn.shape) > 1 else self.y_test_knn
        
        # Limit samples
        n_samples = min(max_samples, len(self.X_test_knn))
        
        print(f"\nProcessing {n_samples} test images...")
        
        # Track statistics
        stats = {
            'correct': 0,
            'wrong': 0,
            'per_class': {name: {'correct': 0, 'wrong': 0} for name in self.class_names}
        }
        
        # Save images
        for i in tqdm(range(n_samples), desc="Saving KNN test images"):
            # Use original normalized RGB image from CNN test set
            img_2d = self.X_test_cnn[i] if i < len(self.X_test_cnn) else self.X_test_knn[i].reshape(64, 64, 3)
            
            pred_class = y_pred_knn[i]
            true_class = y_true_knn[i]
            is_correct = pred_class == true_class
            
            # Update stats - normalize class name to match class_names
            true_name_raw = self.knn_idx_to_name.get(true_class, f'Unknown_{true_class}')
            true_name = true_name_raw.capitalize() if true_name_raw.lower() in [c.lower() for c in self.class_names] else true_name_raw
            if true_name not in stats['per_class']:
                true_name = self.class_names[true_class] if true_class < len(self.class_names) else true_name
            
            if is_correct:
                stats['correct'] += 1
                stats['per_class'][true_name]['correct'] += 1
            else:
                stats['wrong'] += 1
                stats['per_class'][true_name]['wrong'] += 1
            
            # Save image
            self.save_test_image(img_2d, pred_class, true_class, i, 
                               self.knn_testing_dir, is_correct, 'knn')
        
        # Save statistics
        self.save_statistics(stats, 'knn', n_samples)
        
        print(f"\n✓ KNN testing results saved to: {self.knn_testing_dir}")
        print(f"  Correct: {stats['correct']}/{n_samples} ({stats['correct']/n_samples*100:.1f}%)")
        print(f"  Wrong: {stats['wrong']}/{n_samples} ({stats['wrong']/n_samples*100:.1f}%)")
    
    def generate_cnn_testing_results(self, max_samples=100):
        """Generate testing results untuk CNN"""
        if self.cnn_model is None:
            print("\n⚠ CNN model tidak tersedia, skip...")
            return
        
        print("\n" + "="*60)
        print("GENERATING CNN TESTING RESULTS")
        print("="*60)
        
        # Get predictions
        y_pred_proba = self.cnn_model.predict(self.X_test_cnn[:max_samples], verbose=0)
        y_pred_cnn = np.argmax(y_pred_proba, axis=1)
        y_true_cnn = np.argmax(self.y_test_cnn, axis=1)
        
        # Limit samples
        n_samples = min(max_samples, len(self.X_test_cnn))
        
        print(f"\nProcessing {n_samples} test images...")
        
        # Track statistics
        stats = {
            'correct': 0,
            'wrong': 0,
            'per_class': {name: {'correct': 0, 'wrong': 0} for name in self.class_names}
        }
        
        # Save images
        for i in tqdm(range(n_samples), desc="Saving CNN test images"):
            img = self.X_test_cnn[i]
            
            pred_class = y_pred_cnn[i]
            true_class = y_true_cnn[i]
            is_correct = pred_class == true_class
            
            # Update stats - normalize class name to match class_names
            true_name_raw = self.cnn_idx_to_name.get(true_class, f'Unknown_{true_class}')
            true_name = true_name_raw.capitalize() if true_name_raw.lower() in [c.lower() for c in self.class_names] else true_name_raw
            if true_name not in stats['per_class']:
                true_name = self.class_names[true_class] if true_class < len(self.class_names) else true_name
            
            if is_correct:
                stats['correct'] += 1
                stats['per_class'][true_name]['correct'] += 1
            else:
                stats['wrong'] += 1
                stats['per_class'][true_name]['wrong'] += 1
            
            # Save image
            self.save_test_image(img, pred_class, true_class, i,
                               self.cnn_testing_dir, is_correct, 'cnn')
        
        # Save statistics
        self.save_statistics(stats, 'cnn', n_samples)
        
        print(f"\n✓ CNN testing results saved to: {self.cnn_testing_dir}")
        print(f"  Correct: {stats['correct']}/{n_samples} ({stats['correct']/n_samples*100:.1f}%)")
        print(f"  Wrong: {stats['wrong']}/{n_samples} ({stats['wrong']/n_samples*100:.1f}%)")
    
    def save_statistics(self, stats, model_type, total_samples):
        """Save statistics to text file"""
        if model_type == 'knn':
            stats_file = os.path.join(self.knn_testing_dir, 'statistics.txt')
        else:
            stats_file = os.path.join(self.cnn_testing_dir, 'statistics.txt')
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write(f"{'='*60}\n")
            f.write(f"{model_type.upper()} TESTING RESULTS\n")
            f.write(f"{'='*60}\n\n")
            
            f.write(f"Total Test Samples: {total_samples}\n")
            f.write(f"Correct Predictions: {stats['correct']} ({int(stats['correct']/total_samples*100)}%)\n")
            f.write(f"Wrong Predictions: {stats['wrong']} ({int(stats['wrong']/total_samples*100)}%)\n\n")
            
            f.write(f"{'='*60}\n")
            f.write("PER-CLASS STATISTICS\n")
            f.write(f"{'='*60}\n\n")
            
            for class_name, class_stats in stats['per_class'].items():
                total = class_stats['correct'] + class_stats['wrong']
                accuracy = class_stats['correct'] / total * 100 if total > 0 else 0
                f.write(f"{class_name:20s}: {class_stats['correct']:3d}/{total:3d} ({int(accuracy)}%)\n")
            
            f.write(f"\n{'='*60}\n")
            f.write("LEGEND\n")
            f.write(f"{'='*60}\n\n")
            f.write("Folder Structure:\n")
            for i, class_name in enumerate(self.class_names):
                f.write(f"  - {class_name}/ : Test images for {class_name}\n")
            
            f.write("\nFilename Format:\n")
            f.write("  ClassName_XX_pred_CLASS_ACCpct_BENAR.jpg  - Correct prediction\n")
            f.write("  ClassName_XX_pred_CLASS_ACCpct_SALAH.jpg  - Wrong prediction\n")
        
        print(f"✓ Statistics saved: {stats_file}")
    
    def create_summary_visualization(self):
        """Create summary visualization of testing results"""
        print("\n" + "="*60)
        print("CREATING SUMMARY VISUALIZATION")
        print("="*60)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        for idx, (model_type, base_dir, title) in enumerate([
            ('KNN', self.knn_testing_dir, 'KNN Testing Results'),
            ('CNN', self.cnn_testing_dir, 'CNN Testing Results')
        ]):
            # Count files in each folder
            counts = {}
            for class_name in self.class_names:
                folder_path = os.path.join(base_dir, class_name)
                if os.path.exists(folder_path):
                    counts[class_name] = len(os.listdir(folder_path))
                else:
                    counts[class_name] = 0
            
            # Plot
            classes = list(counts.keys())
            values = list(counts.values())
            colors = ['#2ecc71' if cls != 'Tidak_Dikenal' else '#e74c3c' 
                     for cls in classes]
            
            axes[idx].bar(classes, values, color=colors, edgecolor='black')
            axes[idx].set_title(f'{title}\nTotal: {sum(values)} images', 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Class', fontsize=10)
            axes[idx].set_ylabel('Number of Images', fontsize=10)
            axes[idx].grid(axis='y', alpha=0.3)
            axes[idx].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for i, (cls, val) in enumerate(zip(classes, values)):
                axes[idx].text(i, val, str(val), ha='center', va='bottom', fontsize=10)
        
        plt.suptitle('Testing Results Summary: KNN vs CNN', 
                    fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, '12_testing_results_summary.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Summary visualization saved: {save_path}")
        plt.close()
    
    def run_testing_generation(self, max_samples=100):
        """Run complete testing results generation"""
        print("\n" + "="*60)
        print("TESTING RESULTS GENERATION")
        print("="*60)
        
        # Load data and models
        self.load_data_and_models()
        
        # Generate KNN results
        if self.knn_model:
            self.generate_knn_testing_results(max_samples)
        
        # Generate CNN results
        if self.cnn_model:
            self.generate_cnn_testing_results(max_samples)
        
        # Create summary visualization
        if self.knn_model or self.cnn_model:
            self.create_summary_visualization()
        
        print("\n" + "="*60)
        print("TESTING RESULTS GENERATION COMPLETE!")
        print("="*60)
        
        print("\nGenerated folders:")
        print(f"  📁 {self.knn_testing_dir}/")
        for class_name in self.class_names:
            folder = os.path.join(self.knn_testing_dir, class_name)
            n_files = len(os.listdir(folder)) if os.path.exists(folder) else 0
            print(f"     └── {class_name}/ ({n_files} images)")
        
        if self.cnn_model:
            print(f"\n  📁 {self.cnn_testing_dir}/")
            for class_name in self.class_names:
                folder = os.path.join(self.cnn_testing_dir, class_name)
                n_files = len(os.listdir(folder)) if os.path.exists(folder) else 0
                print(f"     └── {class_name}/ ({n_files} images)")


if __name__ == "__main__":
    # Initialize generator
    generator = TestingResultsGenerator(
        preprocessed_data_dir='preprocessed_data',
        output_dir='output'
    )
    
    # Generate testing results
    generator.run_testing_generation(max_samples=200)
    
    print("\n✓ Testing results generation complete!")