"""
MASTER SCRIPT - Running semua pipeline dari awal sampai akhir
1. Preprocessing
2. KNN Training & Evaluation
3. CNN Training & Evaluation
4. Comparison
5. Testing Results Generation
"""

import os
import sys
import time
import subprocess

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print("\n" + "="*60)
    print(f"RUNNING: {description}")
    print("="*60)
    
    start_time = time.time()
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, 
                              text=True, 
                              check=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        
        elapsed = time.time() - start_time
        print(f"\n✓ {description} completed in {elapsed:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {script_name}:")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False

def main():
    print("="*60)
    print("MASTER PIPELINE - VEHICLE DETECTION (HIGH ACCURACY)")
    print("="*60)
    print("\nThis script will run:")
    print("1. Preprocessing (02_preprocessing.py)")
    print("2. KNN Training (03_knn_model.py)")
    print("3. CNN Training (04_cnn_model.py)")
    print("4. Comparison (05_comparison.py)")
    print("5. Testing Results (06_testing_results.py)")
    print("\n" + "="*60)
    
    if len(sys.argv) < 2 or sys.argv[1] != '--auto':
        if sys.stdin and hasattr(sys.stdin, 'isatty') and sys.stdin.isatty():
            try:
                input("Press Enter to start (or Ctrl+C to cancel)...")
            except Exception:
                pass
    
    total_start = time.time()
    
    # Step 1: Preprocessing
    if not run_script('02_preprocessing.py', 'PREPROCESSING'):
        print("\n✗ Pipeline stopped at preprocessing")
        return
    
    # Step 2: KNN
    if not run_script('03_knn_model.py', 'KNN TRAINING & EVALUATION'):
        print("\n✗ Pipeline stopped at KNN")
        return
    
    # Step 3: CNN
    if not run_script('04_cnn_model.py', 'CNN TRAINING & EVALUATION'):
        print("\n✗ Pipeline stopped at CNN")
        return
    
    # Step 4: Comparison
    if not run_script('05_comparison.py', 'MODEL COMPARISON'):
        print("\n✗ Pipeline stopped at comparison")
        return
    
    # Step 5: Testing Results
    if not run_script('06_testing_results.py', 'TESTING RESULTS GENERATION'):
        print("\n✗ Pipeline stopped at testing results")
        return
    
    total_elapsed = time.time() - total_start
    
    print("\n" + "="*60)
    print("✓ ENTIRE PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Total time: {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
    print("\nOutput files:")
    print("  - output/04_knn_confusion_matrix.png")
    print("  - output/04_knn_confusion_matrix_counts.png")
    print("  - output/05_knn_metrics.png")
    print("  - output/06_cnn_training_history.png")
    print("  - output/07_cnn_architecture.png")
    print("  - output/08_overall_comparison.png")
    print("  - output/09_per_class_comparison.png")
    print("  - output/10_confusion_matrix_comparison.png")
    print("  - output/11_radar_chart.png")
    print("  - output/12_testing_results_summary.png")
    print("  - output/KNN/ (200 test images)")
    print("  - output/CNN/ (200 test images)")
    print("  - results/comparison_summary.csv")
    print("="*60)

if __name__ == "__main__":
    main()