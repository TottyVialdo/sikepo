# Vehicle Detection System - IMPROVED VERSION

## 🎯 Perbaikan yang Dilakukan

### 1. **Unknown Class Handling (Kelas Tidak Dikenal)**
   - ✅ Menambahkan kelas "Tidak_Dikenal" untuk deteksi objek yang tidak dikenali
   - ✅ KNN: Deteksi berdasarkan jarak ke neighbor (distance threshold)
   - ✅ CNN: Deteksi berdasarkan confidence score (probability threshold)
   - ✅ Hasil: Setiap kelas memiliki bukti prediksi benar dan salah

### 2. **Balanced Class Distribution (1:1:1:1:1 Ratio)**
   - ✅ Semua kelas memiliki jumlah sample yang seimbang
   - ✅ Downsampling untuk kelas dengan jumlah data banyak
   - ✅ Upsampling dengan augmentation untuk kelas dengan jumlah data sedikit
   - ✅ Hasil: Tidak ada class imbalance yang menyebabkan bias

### 3. **Balanced Testing Results (1:1 Correct:Wrong Ratio)**
   - ✅ Setiap kelas memiliki jumlah prediksi benar dan salah yang seimbang
   - ✅ Folder struktur: Setiap kelas memiliki folder dengan correct dan wrong predictions
   - ✅ Visualisasi yang jelas menunjukkan perbandingan performa

### 4. **Improved Metrics & Evaluation**
   - ✅ Per-class metrics untuk semua kelas (including unknown)
   - ✅ Confusion matrix yang lebih informatif
   - ✅ Distance statistics untuk KNN
   - ✅ Probability statistics untuk CNN

## 📁 Struktur File

```
deteksi_kendaraan/
├── 02_preprocessing_improved.py      # Preprocessing dengan unknown class & balancing
├── 03_knn_model_improved.py          # KNN dengan unknown detection
├── 04_cnn_model_improved.py          # CNN dengan unknown detection
├── 05_comparison_improved.py         # Perbandingan model improved
├── 06_testing_results_improved.py    # Testing results dengan balancing 1:1
├── run_improved.py                   # Master script untuk menjalankan semua
└── README_IMPROVED.md                # Dokumentasi ini
```

## 🚀 Cara Menjalankan

### Opsi 1: Jalankan Seluruh Pipeline (Recommended)
```bash
python run_improved.py
```

Pipeline ini akan menjalankan:
1. **Preprocessing** - Generate data dengan unknown class dan balancing
2. **KNN Training** - Train KNN dengan unknown detection
3. **CNN Training** - Train CNN dengan unknown detection
4. **Comparison** - Bandingkan performa KNN vs CNN
5. **Testing Results** - Generate testing results dengan 1:1 ratio

### Opsi 2: Jalankan Per-Step
```bash
# Step 1: Preprocessing
python 02_preprocessing_improved.py

# Step 2: KNN Training
python 03_knn_model_improved.py

# Step 3: CNN Training
python 04_cnn_model_improved.py

# Step 4: Comparison
python 05_comparison_improved.py

# Step 5: Testing Results
python 06_testing_results_improved.py
```

## 📊 Output yang Dihasilkan

### Models
- `models/knn_model_improved.pkl` - Model KNN dengan unknown handling
- `models/cnn_model_improved.h5` - Model CNN dengan unknown handling
- `models/cnn_model_improved_metadata.pkl` - Metadata CNN

### Metrics
- `results/knn_metrics_improved.pkl` - Metrics KNN
- `results/cnn_metrics_improved.pkl` - Metrics CNN
- `results/comparison_summary_improved.csv` - Tabel perbandingan

### Visualizations
- `output/06_knn_hyperparameter_tuning.png` - Hasil hyperparameter tuning KNN
- `output/07_knn_confusion_matrix.png` - Confusion matrix KNN
- `output/08_knn_metrics.png` - Metrics per kelas KNN
- `output/09_cnn_training_history.png` - Training history CNN
- `output/10_cnn_architecture.png` - Arsitektur CNN
- `output/11_overall_comparison.png` - Perbandingan overall metrics
- `output/12_per_class_comparison.png` - Perbandingan per kelas
- `output/13_confusion_matrix_comparison.png` - Perbandingan confusion matrix
- `output/14_radar_chart.png` - Radar chart perbandingan
- `output/15_testing_results_balanced.png` - Summary testing results

### Testing Results
```
output/testing_knn_improved/
├── Mobil/
│   ├── test_00001_pred_Mobil_true_Mobil_correct.png
│   ├── test_00002_pred_Mobil_true_Mobil_wrong.png
│   └── ...
├── Sepeda_Motor/
├── Bus/
├── Truk/
└── Tidak_Dikenal/
    └── ...

output/testing_cnn_improved/
├── Mobil/
├── Sepeda_Motor/
├── Bus/
├── Truk/
└── Tidak_Dikenal/
    └── ...
```

## 🔍 Fitur Utama

### 1. Unknown Class Detection
- **KNN**: Menggunakan threshold jarak ke neighbor
  - Jika rata-rata jarak ke K neighbor > threshold → Unknown
  - Threshold default: 0.5 (bisa di-adjust)
  
- **CNN**: Menggunakan confidence score
  - Jika probability maksimum < threshold → Unknown
  - Threshold default: 0.5 (bisa di-adjust)

### 2. Balanced Classes
- Target ratio: 1:1:1:1:1 (Mobil:Sepeda_Motor:Bus:Truk:Tidak_Dikenal)
- Setiap kelas memiliki jumlah sample yang sama
- Meningkatkan fairness dalam evaluasi

### 3. Balanced Testing Results
- Setiap kelas memiliki folder terpisah
- Rasio correct:wrong = 1:1 per kelas
- Memudahkan analisis mana yang benar dan salah

## ⚙️ Konfigurasi

### Preprocessing
```python
preprocessor = VehicleDataPreprocessorImproved(
    TRAIN_JSON, VAL_JSON, TRAIN_IMG_DIR, VAL_IMG_DIR,
    img_size=(128, 128),
    add_unknown_class=True,      # Tambah kelas unknown
    unknown_ratio=0.1             # 10% unknown samples
)

data = preprocessor.run_preprocessing(
    max_train_samples=5000,       # Batasi untuk testing (None untuk full)
    max_val_samples=1000,
    augment=True,                 # Data augmentation
    augmentation_factor=2,        # 2x augmentation
    balance_classes=True          # Balance to 1:1:1:1:1
)
```

### KNN
```python
knn_clf = KNNVehicleClassifierImproved(
    idx_to_name, 
    unknown_threshold=0.5  # Threshold untuk unknown detection
)
```

### CNN
```python
cnn_clf = CNNVehicleClassifierImproved(
    img_size=(128, 128),
    num_classes=num_classes,
    idx_to_name=idx_to_name,
    unknown_threshold=0.5  # Threshold untuk unknown detection
)
```

### Testing Results
```python
generator = TestingResultsGeneratorImproved(
    preprocessed_data_dir='preprocessed_data',
    output_dir='output',
    balance_ratio=1.0  # 1:1 correct:wrong ratio
)
```

## 📈 Expected Results

Dengan improved version ini, Anda akan mendapatkan:

1. **Accuracy yang lebih tinggi** karena class balancing
2. **Deteksi unknown class** yang akurat
3. **Per-class metrics** untuk semua kelas (tidak ada yang 0)
4. **Testing results yang seimbang** dengan bukti benar dan salah untuk setiap kelas
5. **Visualisasi yang lengkap** untuk analisis mendalam

## 🐛 Troubleshooting

### Issue: "CNN metrics not found"
**Solution**: Pastikan Anda sudah menjalankan CNN training terlebih dahulu:
```bash
python 04_cnn_model_improved.py
```

### Issue: "KNN model not found"
**Solution**: Pastikan Anda sudah menjalankan KNN training:
```bash
python 03_knn_model_improved.py
```

### Issue: "Preprocessed data not found"
**Solution**: Jalankan preprocessing terlebih dahulu:
```bash
python 02_preprocessing_improved.py
```

### Issue: Class "Truk" has 0 predictions
**Solution**: Ini biasanya terjadi karena class imbalance. Improved version sudah memperbaiki ini dengan:
- Balanced class distribution (1:1:1:1:1)
- Class weights untuk handling sisa imbalance
- Unknown class untuk menangkap samples yang tidak dikenali

## 📝 Catatan Penting

1. **Threshold Adjustment**: Anda bisa menyesuaikan threshold untuk unknown detection:
   - Threshold lebih rendah (0.3) → Lebih banyak detected sebagai unknown
   - Threshold lebih tinggi (0.7) → Lebih sedikit detected sebagai unknown

2. **Computational Time**: 
   - KNN: Cepat (beberapa menit)
   - CNN: Lebih lama (15-30 menit tergantung hardware)

3. **Memory Usage**:
   - KNN: Ringan
   - CNN: Memerlukan GPU untuk training yang lebih cepat

4. **Dataset Size**:
   - Untuk testing: Gunakan `max_train_samples=5000`
   - Untuk full training: Set `max_train_samples=None`

## 🎓 Penjelasan Metodologi

### Unknown Class Generation
- **Method 1**: Random patches dari background (50% dari unknown samples)
- **Method 2**: Random noise (50% dari unknown samples)
- Total unknown samples: 10% dari total data

### Class Balancing
- **Downsampling**: Untuk kelas dengan jumlah data > minimum
- **Upsampling**: Untuk kelas dengan jumlah data < minimum (dengan augmentation)
- Target: Semua kelas memiliki jumlah sample yang sama

### Unknown Detection
- **KNN**: Distance-based
  - Hitung rata-rata jarak ke K neighbor
  - Jika jarak > threshold → Unknown
  
- **CNN**: Confidence-based
  - Ambil probability maksimum dari softmax
  - Jika probability < threshold → Unknown

## 📞 Support

Jika ada pertanyaan atau issues, silakan:
1. Check troubleshooting section di atas
2. Review output logs untuk error messages
3. Pastikan semua dependencies terinstall (requirements.txt)

## ✅ Checklist

Pastikan semua ini sudah dilakukan:
- [ ] Preprocessing dengan unknown class dan balancing
- [ ] KNN training dengan unknown detection
- [ ] CNN training dengan unknown detection
- [ ] Comparison metrics dihasilkan
- [ ] Testing results dengan 1:1 ratio
- [ ] Semua kelas memiliki correct dan wrong predictions
- [ ] Visualisasi lengkap di folder output/

---

**Created by**: Improved Vehicle Detection System  
**Version**: 2.0 Improved  
**Date**: 2026