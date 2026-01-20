#!/usr/bin/env python3
"""Launch script for optimized EndoUC training on L40S"""

import os
import sys
import torch
from gpu_utils import check_l40s_availability, optimize_l40s_settings, estimate_training_time
from model import EndoUCModel
from dataset import load_and_preprocess_data

def main():
    print("🚀 EndoUC Training Launcher for L40S")
    print("="*50)
    
    # Check GPU
    if not check_l40s_availability():
        print("\n⚠️  Warning: L40S not detected. Some optimizations may not apply.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(0)
    
    # Apply optimizations
    optimize_l40s_settings()
    
    # Load data for estimation
    print("\n📊 Loading dataset for training time estimation...")
    df = load_and_preprocess_data()
    model = EndoUCModel()
    
    # Estimate training time
    estimate_training_time(
        model=model,
        dataset_size=len(df) * 0.8,  # Training split
        batch_size=32,
        epochs=15
    )
    
    print("\n" + "="*50)
    print("Ready to start training!")
    print("\nOptions:")
    print("1. Start training with optimized settings")
    print("2. Run GPU monitoring")
    print("3. Test model before training")
    print("4. Exit")
    
    choice = input("\nSelect option (1-4): ")
    
    if choice == '1':
        print("\n🎯 Starting optimized training...")
        os.system("python train_optimized.py")
    elif choice == '2':
        print("\n📈 Starting GPU monitoring...")
        from gpu_utils import monitor_during_training
        monitor_during_training()
    elif choice == '3':
        print("\n🧪 Testing model...")
        os.system("python test_model.py")
    else:
        print("Goodbye! 👋")
        sys.exit(0)

if __name__ == "__main__":
    main()
