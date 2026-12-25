"""
Validation Step 1: Baseline Sanity Check

Quick test to verify data pipeline is correct and a simple CNN can achieve
expected accuracy on UCI-HAR (~85-92%).

If this fails, fix data pipeline before proceeding with advanced techniques.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.uci_har import load_uci_har, get_6channel_data


def build_baseline_cnn(input_shape, num_classes):
    """
    Minimal CNN for sanity check.
    Target: ~85-92% on UCI-HAR
    """
    model = models.Sequential([
        # Conv Block 1
        layers.Conv1D(32, kernel_size=5, activation='relu', 
                      padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        # Conv Block 2
        layers.Conv1D(64, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        # Conv Block 3
        layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        
        # Classification Head
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def build_depthwise_separable_cnn(input_shape, num_classes):
    """
    Lightweight CNN using depthwise separable convolutions.
    This will be the basis for EfficientHAR-Lite.
    """
    model = models.Sequential([
        # Initial standard conv to expand channels
        layers.Conv1D(32, kernel_size=3, activation='relu', 
                      padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        
        # Depthwise Separable Block 1
        layers.SeparableConv1D(64, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        # Depthwise Separable Block 2
        layers.SeparableConv1D(128, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        # Depthwise Separable Block 3
        layers.SeparableConv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        
        # Classification Head
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def run_validation(use_6_channels: bool = True, epochs: int = 30, 
                   model_type: str = 'baseline', seed: int = 42):
    """
    Run baseline validation.
    
    Args:
        use_6_channels: Use 6 channels (acc+gyro) vs 9 channels (all)
        epochs: Training epochs
        model_type: 'baseline' or 'depthwise'
        seed: Random seed for reproducibility
    
    Returns:
        dict with validation results
    """
    # Set random seeds for reproducibility
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    print("=" * 60)
    print("VALIDATION STEP 1: Baseline Sanity Check")
    print(f"Random seed: {seed}")
    print("=" * 60)
    
    # Load data
    data = load_uci_har()
    if use_6_channels:
        data = get_6channel_data(data)
        print(f"Using 6 channels (accelerometer + gyroscope)")
    
    X_train, y_train = data['X_train'], data['y_train']
    X_test, y_test = data['X_test'], data['y_test']
    
    # Normalize per channel
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    X_train = (X_train - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    
    # One-hot encode labels
    y_train_cat = keras.utils.to_categorical(y_train, data['n_classes'])
    y_test_cat = keras.utils.to_categorical(y_test, data['n_classes'])
    
    # Build model
    input_shape = (data['window_size'], data['n_channels'])
    if model_type == 'depthwise':
        model = build_depthwise_separable_cnn(input_shape, data['n_classes'])
    else:
        model = build_baseline_cnn(input_shape, data['n_classes'])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\nModel: {model_type}")
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")
    
    # Train
    print(f"\nTraining for {epochs} epochs...")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', 
            patience=10, 
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    history = model.fit(
        X_train, y_train_cat,
        validation_split=0.1,
        epochs=epochs,
        batch_size=64,
        callbacks=callbacks,
        verbose=0
    )
    
    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Predictions
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred_classes,
        target_names=list(data['activity_labels'].values())
    ))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_classes)
    
    # Validation verdict
    print("\n" + "=" * 60)
    print("VALIDATION VERDICT")
    print("=" * 60)
    
    if test_acc >= 0.90:
        verdict = "PASS - Excellent baseline"
        status = "✓"
    elif test_acc >= 0.85:
        verdict = "PASS - Good baseline, proceed with confidence"
        status = "✓"
    elif test_acc >= 0.80:
        verdict = "MARGINAL - Baseline acceptable, minor issues possible"
        status = "~"
    else:
        verdict = "FAIL - Data pipeline may have issues, investigate before proceeding"
        status = "✗"
    
    print(f"\n{status} {verdict}")
    print(f"  Expected: 85-92%")
    print(f"  Achieved: {test_acc*100:.2f}%")
    
    # Save results
    results = {
        'test_accuracy': test_acc,
        'test_loss': test_loss,
        'total_params': total_params,
        'model_type': model_type,
        'epochs_trained': len(history.history['loss']),
        'verdict': verdict,
        'confusion_matrix': cm,
        'history': history.history
    }
    
    return results, model, data


def plot_results(results, data, save_path: str = None):
    """Plot training history and confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Training history - accuracy
    axes[0].plot(results['history']['accuracy'], label='Train')
    axes[0].plot(results['history']['val_accuracy'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Training history - loss
    axes[1].plot(results['history']['loss'], label='Train')
    axes[1].plot(results['history']['val_loss'], label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Confusion matrix
    sns.heatmap(
        results['confusion_matrix'],
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=list(data['activity_labels'].values()),
        yticklabels=list(data['activity_labels'].values()),
        ax=axes[2]
    )
    axes[2].set_xlabel('Predicted')
    axes[2].set_ylabel('True')
    axes[2].set_title(f"Confusion Matrix (Acc: {results['test_accuracy']*100:.1f}%)")
    plt.setp(axes[2].get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Run both baseline and depthwise separable for comparison
    print("\n" + "=" * 60)
    print("Running Baseline CNN validation...")
    print("=" * 60)
    results_baseline, model_baseline, data = run_validation(
        model_type='baseline', 
        epochs=30
    )
    
    print("\n" + "=" * 60)
    print("Running Depthwise Separable CNN validation...")
    print("=" * 60)
    results_dscnn, model_dscnn, _ = run_validation(
        model_type='depthwise', 
        epochs=30
    )
    
    # Comparison
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\nBaseline CNN:")
    print(f"  Accuracy: {results_baseline['test_accuracy']*100:.2f}%")
    print(f"  Parameters: {results_baseline['total_params']:,}")
    
    print(f"\nDepthwise Separable CNN:")
    print(f"  Accuracy: {results_dscnn['test_accuracy']*100:.2f}%")
    print(f"  Parameters: {results_dscnn['total_params']:,}")
    print(f"  Parameter reduction: {(1 - results_dscnn['total_params']/results_baseline['total_params'])*100:.1f}%")
    
    # Plot results
    os.makedirs('results', exist_ok=True)
    plot_results(results_baseline, data, 'results/baseline_validation.png')
