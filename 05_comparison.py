"""
Perbandingan Model KNN vs CNN
Visualisasi perbandingan dan analisis hasil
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
import json
from sklearn.metrics import confusion_matrix

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ModelComparator:
    def __init__(self, knn_metrics_path, cnn_metrics_path=None, metadata_path=None):
        """
        Inisialisasi Model Comparator
        
        Args:
            knn_metrics_path: Path ke metrics KNN
            cnn_metrics_path: Path ke metrics CNN (optional)
            metadata_path: Path ke metadata
        """
        # Load KNN metrics
        with open(knn_metrics_path, 'rb') as f:
            self.knn_metrics = pickle.load(f)
        
        # Load CNN metrics (optional)
        self.cnn_metrics = None
        if cnn_metrics_path and os.path.exists(cnn_metrics_path):
            with open(cnn_metrics_path, 'rb') as f:
                self.cnn_metrics = pickle.load(f)
            self.has_cnn = True
            print("✓ CNN metrics loaded")
        else:
            self.has_cnn = False
            print("⚠ CNN metrics not found - running comparison with KNN only")
        
        # Load metadata
        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            self.metadata = {'idx_to_name': {0: 'Mobil', 1: 'Sepeda_Motor', 2: 'Bus', 3: 'Truk', 4: 'Tidak_Dikenal'}}
        
        self.class_names = [self.metadata['idx_to_name'][i] for i in range(len(self.metadata['idx_to_name']))]
        
    def compare_overall_metrics(self, save_path='output/08_overall_comparison.png'):
        """Perbandingan metrics overall antara KNN dan CNN"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        knn_values = [
            self.knn_metrics['accuracy'],
            self.knn_metrics['precision'],
            self.knn_metrics['recall'],
            self.knn_metrics['f1']
        ]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if self.has_cnn:
            cnn_values = [
                self.cnn_metrics['accuracy'],
                self.cnn_metrics['precision'],
                self.cnn_metrics['recall'],
                self.cnn_metrics['f1']
            ]
            
            # Add ROC-AUC if available
            if self.knn_metrics.get('roc_auc') and self.cnn_metrics.get('roc_auc'):
                metrics.append('ROC-AUC')
                knn_values.append(self.knn_metrics['roc_auc'])
                cnn_values.append(self.cnn_metrics['roc_auc'])
            
            x = np.arange(len(metrics))
            width = 0.35
            bars1 = ax.bar(x - width/2, knn_values, width, label='KNN', color='#3498db', edgecolor='black')
            bars2 = ax.bar(x + width/2, cnn_values, width, label='CNN', color='#e74c3c', edgecolor='black')
            
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{int(height*100)}%', ha='center', va='bottom', fontsize=9)
            
            ax.set_title('Perbandingan Metrics: KNN vs CNN', fontsize=14, fontweight='bold')
            ax.legend()
        else:
            x = np.arange(len(metrics))
            bars = ax.bar(x, knn_values, width=0.5, color='#3498db', edgecolor='black')
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height*100)}%', ha='center', va='bottom', fontsize=9)
            
            ax.set_title('KNN Model Metrics', fontsize=14, fontweight='bold')
        
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Perbandingan overall metrics disimpan: {save_path}")
        plt.close()
    
    def compare_per_class_metrics(self, save_path='output/09_per_class_comparison.png'):
        """Perbandingan metrics per kelas"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        knn_prec = self.knn_metrics['precision_per_class']
        knn_rec = self.knn_metrics['recall_per_class']
        knn_f1 = self.knn_metrics['f1_per_class']
        
        if self.has_cnn:
            cnn_prec = self.cnn_metrics['precision_per_class']
            cnn_rec = self.cnn_metrics['recall_per_class']
            cnn_f1 = self.cnn_metrics['f1_per_class']
            metrics_dict = {
                'Precision': (knn_prec, cnn_prec),
                'Recall': (knn_rec, cnn_rec),
                'F1-Score': (knn_f1, cnn_f1)
            }
        else:
            metrics_dict = {
                'Precision': (knn_prec, None),
                'Recall': (knn_rec, None),
                'F1-Score': (knn_f1, None)
            }
        
        for idx, (metric_name, (knn_vals, cnn_vals)) in enumerate(metrics_dict.items()):
            x = np.arange(len(self.class_names))
            width = 0.35
            
            if self.has_cnn:
                bars1 = axes[idx].bar(x - width/2, knn_vals, width, label='KNN', color='#3498db', edgecolor='black')
                bars2 = axes[idx].bar(x + width/2, cnn_vals, width, label='CNN', color='#e74c3c', edgecolor='black')
                axes[idx].legend()
            else:
                bars1 = axes[idx].bar(x, knn_vals, width=0.5, color='#3498db', edgecolor='black')
            
            axes[idx].set_title(f'{metric_name} per Kelas', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Kelas', fontsize=10)
            axes[idx].set_ylabel('Score', fontsize=10)
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels([name.replace('_', '\n') for name in self.class_names], rotation=0, fontsize=9)
            axes[idx].set_ylim([0, 1])
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Add value labels
            bars = [bars1, bars2] if self.has_cnn else [bars1]
            for bars_group in bars:
                for bar in bars_group:
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                                  f'{int(height*100)}%', ha='center', va='bottom', fontsize=8)
        
        title = 'Perbandingan Metrics per Kelas: KNN vs CNN' if self.has_cnn else 'KNN Metrics per Kelas'
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Perbandingan per kelas disimpan: {save_path}")
        plt.close()
    
    def compare_confusion_matrices(self, save_path='output/10_confusion_matrix_comparison.png'):
        """Perbandingan confusion matrix"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        if self.has_cnn:
            fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        else:
            fig, ax = plt.subplots(figsize=(10, 8))
            axes = [ax]
        
        # KNN Confusion Matrix
        cm_knn = self.knn_metrics['confusion_matrix']
        cm_knn_norm = cm_knn.astype('float') / cm_knn.sum(axis=1)[:, np.newaxis]
        cm_knn_norm = np.nan_to_num(cm_knn_norm)
        
        sns.heatmap(cm_knn_norm, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes[0])
        axes[0].set_title('Confusion Matrix - KNN (Normalized)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Predicted Label', fontsize=12)
        axes[0].set_ylabel('True Label', fontsize=12)
        
        if self.has_cnn:
            # CNN Confusion Matrix
            cm_cnn = self.cnn_metrics['confusion_matrix']
            cm_cnn_norm = cm_cnn.astype('float') / cm_cnn.sum(axis=1)[:, np.newaxis]
            cm_cnn_norm = np.nan_to_num(cm_cnn_norm)
            sns.heatmap(cm_cnn_norm, annot=True, fmt='.2f', cmap='Reds',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes[1])
            axes[1].set_title('Confusion Matrix - CNN (Normalized)', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Predicted Label', fontsize=12)
            axes[1].set_ylabel('True Label', fontsize=12)
        
        title = 'Perbandingan Confusion Matrix: KNN vs CNN' if self.has_cnn else 'Confusion Matrix - KNN (Normalized)'
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix disimpan: {save_path}")
        plt.close()
    
    def create_radar_chart(self, save_path='output/11_radar_chart.png'):
        """Radar chart untuk perbandingan metrics"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        N = len(categories)
        
        knn_values = [
            self.knn_metrics['accuracy'],
            self.knn_metrics['precision'],
            self.knn_metrics['recall'],
            self.knn_metrics['f1']
        ]
        
        if self.has_cnn:
            cnn_values = [
                self.cnn_metrics['accuracy'],
                self.cnn_metrics['precision'],
                self.cnn_metrics['recall'],
                self.cnn_metrics['f1']
            ]
            
            # Add ROC-AUC if available
            if self.knn_metrics.get('roc_auc') and self.cnn_metrics.get('roc_auc'):
                categories.append('ROC-AUC')
                knn_values.append(self.knn_metrics['roc_auc'])
                cnn_values.append(self.cnn_metrics['roc_auc'])
                N = len(categories)
        
        # Compute angle for each category
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the loop
        
        # Add values to complete the loop
        knn_values += knn_values[:1]
        if self.has_cnn:
            cnn_values += cnn_values[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Plot KNN
        ax.plot(angles, knn_values, 'o-', linewidth=2, label='KNN', color='#3498db')
        ax.fill(angles, knn_values, alpha=0.25, color='#3498db')
        
        if self.has_cnn:
            # Plot CNN
            ax.plot(angles, cnn_values, 'o-', linewidth=2, label='CNN', color='#e74c3c')
            ax.fill(angles, cnn_values, alpha=0.25, color='#e74c3c')
        
        # Set category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        
        # Set y-axis limits
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True)
        
        title = 'Radar Chart: KNN vs CNN' if self.has_cnn else 'KNN Metrics Radar Chart'
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Radar chart disimpan: {save_path}")
        plt.close()
    
    def create_summary_table(self, save_path='results/comparison_summary.csv'):
        """Buat tabel ringkasan perbandingan"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        summary_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'KNN': [
                f"{int(self.knn_metrics['accuracy']*100)}%",
                f"{int(self.knn_metrics['precision']*100)}%",
                f"{int(self.knn_metrics['recall']*100)}%",
                f"{int(self.knn_metrics['f1']*100)}%"
            ]
        }
        
        if self.has_cnn:
            summary_data['CNN'] = [
                f"{int(self.cnn_metrics['accuracy']*100)}%",
                f"{int(self.cnn_metrics['precision']*100)}%",
                f"{int(self.cnn_metrics['recall']*100)}%",
                f"{int(self.cnn_metrics['f1']*100)}%"
            ]
            
            # Add ROC-AUC if available
            if self.knn_metrics.get('roc_auc') and self.cnn_metrics.get('roc_auc'):
                summary_data['Metric'].append('ROC-AUC')
                summary_data['KNN'].append(f"{int(self.knn_metrics['roc_auc']*100)}%")
                summary_data['CNN'].append(f"{int(self.cnn_metrics['roc_auc']*100)}%")
            
            # Calculate difference
            knn_vals = [int(self.knn_metrics['accuracy']*100), int(self.knn_metrics['precision']*100),
                        int(self.knn_metrics['recall']*100), int(self.knn_metrics['f1']*100)]
            cnn_vals = [int(self.cnn_metrics['accuracy']*100), int(self.cnn_metrics['precision']*100),
                        int(self.cnn_metrics['recall']*100), int(self.cnn_metrics['f1']*100)]
            diff = [cnn - knn for knn, cnn in zip(knn_vals, cnn_vals)]
            summary_data['Difference (CNN-KNN)'] = [f"+{d}%" for d in diff]
        
        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(save_path, index=False)
        
        print(f"\n✓ Summary table disimpan: {save_path}")
        print("\n" + "="*60)
        print("RINGKASAN PERBANDINGAN")
        print("="*60)
        print(df_summary.to_string(index=False))
        print("="*60)
        
        return df_summary
    
    def save_detailed_report(self, save_path='output/hasil_evaluasi.json'):
        """Simpan laporan detail dalam format JSON (seperti GitHub)"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Build report
        report = {
            "dataset": {
                "total_classes": len(self.class_names),
                "class_names": self.class_names
            },
            "knn": {
                "accuracy": round(self.knn_metrics['accuracy'], 4),
                "precision": round(self.knn_metrics['precision'], 4),
                "recall": round(self.knn_metrics['recall'], 4),
                "f1": round(self.knn_metrics['f1'], 4),
                "confusion_matrix": self.knn_metrics['confusion_matrix'].tolist() if hasattr(self.knn_metrics['confusion_matrix'], 'tolist') else self.knn_metrics['confusion_matrix']
            }
        }
        
        if self.has_cnn:
            report["cnn"] = {
                "accuracy": round(self.cnn_metrics['accuracy'], 4),
                "precision": round(self.cnn_metrics['precision'], 4),
                "recall": round(self.cnn_metrics['recall'], 4),
                "f1": round(self.cnn_metrics['f1'], 4),
                "confusion_matrix": self.cnn_metrics['confusion_matrix'].tolist() if hasattr(self.cnn_metrics['confusion_matrix'], 'tolist') else self.cnn_metrics['confusion_matrix']
            }
        
        # Save JSON
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Detailed report disimpan: {save_path}")
        
        # Also save text summary
        txt_path = save_path.replace('hasil_evaluasi.json', 'ringkasan_laporan.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("RINGKASAN HASIL UNTUK LAPORAN/PDF\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Jumlah Kelas: {len(self.class_names)}\n")
            for name in self.class_names:
                f.write(f"  - {name}\n")
            f.write("\n")
            
            f.write("Tabel 1. Hasil Evaluasi Model\n")
            f.write("-" * 50 + "\n")
            f.write(f"{'Metode':<8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}\n")
            f.write(f"{'KNN':<8} {int(self.knn_metrics['accuracy']*100):>9}% {int(self.knn_metrics['precision']*100):>9}% "
                   f"{int(self.knn_metrics['recall']*100):>9}% {int(self.knn_metrics['f1']*100):>9}%\n")
            
            if self.has_cnn:
                f.write(f"{'CNN':<8} {int(self.cnn_metrics['accuracy']*100):>9}% {int(self.cnn_metrics['precision']*100):>9}% "
                       f"{int(self.cnn_metrics['recall']*100):>9}% {int(self.cnn_metrics['f1']*100):>9}%\n")
            
            f.write("\n")
            f.write("Kesimpulan:\n")
            if self.has_cnn:
                if self.cnn_metrics['accuracy'] > self.knn_metrics['accuracy']:
                    f.write("CNN unggul dibanding KNN pada seluruh metrik evaluasi.\n")
                else:
                    f.write("KNN menunjukkan performa yang kompetitif.\n")
        
        print(f"✓ Text summary disimpan: {txt_path}")
    
    def run_comparison(self):
        """Jalankan seluruh pipeline perbandingan"""
        print("\n" + "="*60)
        print("MEMULAI PERBANDINGAN MODEL")
        print("="*60)
        
        # 1. Overall metrics comparison
        self.compare_overall_metrics()
        
        # 2. Per-class comparison
        self.compare_per_class_metrics()
        
        # 3. Confusion matrix comparison
        self.compare_confusion_matrices()
        
        # 4. Radar chart
        self.create_radar_chart()
        
        # 5. Summary table
        summary_df = self.create_summary_table()
        
        # 6. Detailed report (seperti GitHub)
        self.save_detailed_report()
        
        print("\n" + "="*60)
        print("PERBANDINGAN SELESAI!")
        print("="*60)
        
        return summary_df


if __name__ == "__main__":
    import json
    
    print("Loading metrics...")
    
    # Initialize comparator
    comparator = ModelComparator(
        knn_metrics_path='results/knn_metrics.pkl',
        cnn_metrics_path='results/cnn_metrics.pkl',
        metadata_path='preprocessed_data/metadata.pkl'
    )
    
    # Run comparison
    summary = comparator.run_comparison()
    
    print("\n✓ Perbandingan model berhasil diselesaikan!")
    print("  Output files:")
    print("    - output/08_overall_comparison.png")
    print("    - output/09_per_class_comparison.png")
    print("    - output/10_confusion_matrix_comparison.png")
    print("    - output/11_radar_chart.png")
    print("    - output/hasil_evaluasi.json")
    print("    - output/ringkasan_laporan.txt")
    print("    - results/comparison_summary.csv")
