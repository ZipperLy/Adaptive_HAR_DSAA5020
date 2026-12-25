"""
Quantization-Aware Training (QAT) for EfficientHAR-Lite

QAT simulates quantization during training, allowing the model to learn
to be robust to quantization noise.

This module provides two implementations:
1. Using tensorflow_model_optimization (for Sequential/Functional models without custom layers)
2. Manual QAT using noise injection fine-tuning (for models with custom layers like ChannelAttention)

Empirical finding: Manual noise injection QAT provides inconsistent results -
beneficial on some configurations but harmful on others. Dynamic range
quantization is near-lossless and makes QAT largely unnecessary for deployment.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Dict, Any, Optional
from pathlib import Path

# Check if tensorflow_model_optimization is available
TFMOT_AVAILABLE = False
try:
    import tensorflow_model_optimization as tfmot
    TFMOT_AVAILABLE = True
except ImportError:
    pass


def apply_qat_to_model(model: keras.Model) -> keras.Model:
    """
    Apply Quantization-Aware Training to a Keras model using tfmot.
    
    Note: This only works with Sequential/Functional models without custom layers.
    
    Args:
        model: Pre-trained Keras model
        
    Returns:
        QAT-enabled model ready for fine-tuning
        
    Raises:
        ValueError: If model has custom layers that tfmot can't handle
    """
    if not TFMOT_AVAILABLE:
        raise ImportError("tensorflow_model_optimization not installed")
    
    # Try to apply quantization
    quantize_model = tfmot.quantization.keras.quantize_model
    qat_model = quantize_model(model)
    
    return qat_model


class QuantizationNoiseCallback(keras.callbacks.Callback):
    """
    Callback that adds quantization-like noise to weights during training.
    
    This helps the model become robust to quantization effects.
    """
    
    def __init__(self, noise_scale: float = 0.01):
        super().__init__()
        self.noise_scale = noise_scale
    
    def on_epoch_end(self, epoch, logs=None):
        """Add noise to weights at end of each epoch."""
        for layer in self.model.layers:
            if hasattr(layer, 'kernel') and layer.kernel is not None:
                weights = layer.get_weights()
                if len(weights) > 0:
                    noisy_weights = []
                    for w in weights:
                        # Add noise proportional to weight magnitude
                        w_scale = np.max(np.abs(w)) + 1e-8
                        noise = np.random.uniform(
                            -self.noise_scale * w_scale,
                            self.noise_scale * w_scale,
                            w.shape
                        ).astype(w.dtype)
                        noisy_weights.append(w + noise)
                    layer.set_weights(noisy_weights)


def simulate_quantization_on_weights(model: keras.Model, bits: int = 8) -> None:
    """
    Apply simulated quantization to model weights in-place.
    
    Args:
        model: Keras model
        bits: Number of bits for quantization
    """
    num_levels = 2 ** bits
    
    for layer in model.layers:
        if hasattr(layer, 'kernel') and layer.kernel is not None:
            weights = layer.get_weights()
            if len(weights) > 0:
                quantized_weights = []
                for w in weights:
                    w_min, w_max = np.min(w), np.max(w)
                    if w_max - w_min < 1e-8:
                        quantized_weights.append(w)
                        continue
                    
                    scale = (w_max - w_min) / (num_levels - 1)
                    quantized = np.round((w - w_min) / scale)
                    quantized = np.clip(quantized, 0, num_levels - 1)
                    dequantized = quantized * scale + w_min
                    quantized_weights.append(dequantized.astype(w.dtype))
                
                layer.set_weights(quantized_weights)


def train_with_manual_qat(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    qat_epochs: int = 10,
    batch_size: int = 64,
    output_dir: str = 'outputs',
    seed: int = 42,
    noise_scale: float = 0.01
) -> Dict[str, Any]:
    """
    Manual QAT implementation using noise injection fine-tuning.
    
    This approach works with any model architecture including custom layers.
    
    Process:
    1. Evaluate original model
    2. Clone model and fine-tune with quantization noise injection
    3. Apply simulated quantization to weights
    4. Convert to TFLite INT8
    5. Compare with regular INT8 quantization
    
    Args:
        model: Pre-trained Keras model
        X_train: Training data
        y_train: Training labels (integer indices)
        X_test: Test data
        y_test: Test labels (integer indices)
        qat_epochs: Epochs for QAT fine-tuning
        batch_size: Batch size
        output_dir: Output directory
        seed: Random seed
        noise_scale: Scale of quantization noise (default: 0.01)
        
    Returns:
        Dictionary with results
    """
    from .quantization import convert_to_tflite_int8, create_representative_dataset, TFLiteEvaluator
    
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    os.makedirs(output_dir, exist_ok=True)
    
    num_classes = len(np.unique(y_train))
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    # Evaluate original model
    original_loss, original_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Original model accuracy: {original_acc*100:.2f}%")
    
    # Get regular INT8 results for comparison
    print("\n--- Regular INT8 Quantization (baseline) ---")
    rep_dataset = create_representative_dataset(X_train)
    regular_tflite_path = os.path.join(output_dir, 'model_int8_no_qat.tflite')
    regular_tflite = convert_to_tflite_int8(model, rep_dataset, regular_tflite_path)
    
    regular_evaluator = TFLiteEvaluator(regular_tflite)
    regular_int8_results = regular_evaluator.evaluate(X_test, y_test)
    print(f"Regular INT8 accuracy: {regular_int8_results['accuracy']*100:.2f}%")
    print(f"Regular INT8 drop: {(original_acc - regular_int8_results['accuracy'])*100:.2f}%")
    
    # Clone model for QAT fine-tuning
    print("\n--- Manual QAT Fine-tuning ---")
    print(f"Fine-tuning for {qat_epochs} epochs with noise injection...")
    
    # Clone model using clone_model (avoids serialization issues with custom layers)
    qat_model = tf.keras.models.clone_model(model)
    qat_model.set_weights(model.get_weights())
    
    # Compile with lower learning rate
    qat_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Split validation set
    val_split = int(0.1 * len(X_train))
    indices = np.random.permutation(len(X_train))
    val_idx, train_idx = indices[:val_split], indices[val_split:]
    
    X_val, y_val_cat = X_train[val_idx], y_train_cat[val_idx]
    X_train_qat, y_train_qat = X_train[train_idx], y_train_cat[train_idx]
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            mode='max'
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6
        ),
        QuantizationNoiseCallback(noise_scale=noise_scale)
    ]
    
    # Fine-tune with noise injection
    history = qat_model.fit(
        X_train_qat, y_train_qat,
        validation_data=(X_val, y_val_cat),
        epochs=qat_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0
    )
    
    # Evaluate QAT model (float)
    qat_loss, qat_acc = qat_model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"QAT model accuracy (float): {qat_acc*100:.2f}%")
    
    # Apply simulated quantization to weights before conversion
    print("\nApplying simulated weight quantization...")
    simulate_quantization_on_weights(qat_model, bits=8)
    
    # Evaluate after weight quantization
    post_quant_loss, post_quant_acc = qat_model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"After weight quantization: {post_quant_acc*100:.2f}%")
    
    # Convert to TFLite INT8
    print("\nConverting to TFLite INT8...")
    qat_tflite_path = os.path.join(output_dir, 'model_qat_int8.tflite')
    qat_tflite = convert_to_tflite_int8(qat_model, rep_dataset, qat_tflite_path)
    
    qat_evaluator = TFLiteEvaluator(qat_tflite)
    qat_int8_results = qat_evaluator.evaluate(X_test, y_test)
    
    # Results
    print("\n" + "=" * 60)
    print("MANUAL QAT RESULTS")
    print("=" * 60)
    print(f"Original Float32:     {original_acc*100:.2f}%")
    print(f"QAT Float32:          {qat_acc*100:.2f}%")
    print(f"Regular INT8:         {regular_int8_results['accuracy']*100:.2f}% (drop: {(original_acc - regular_int8_results['accuracy'])*100:.2f}%)")
    print(f"QAT INT8:             {qat_int8_results['accuracy']*100:.2f}% (drop: {(qat_acc - qat_int8_results['accuracy'])*100:.2f}%)")
    print(f"QAT Improvement:      {(qat_int8_results['accuracy'] - regular_int8_results['accuracy'])*100:+.2f}%")
    
    return {
        'original_accuracy': original_acc,
        'qat_float_accuracy': qat_acc,
        'regular_int8_accuracy': regular_int8_results['accuracy'],
        'qat_int8_accuracy': qat_int8_results['accuracy'],
        'regular_int8_drop': original_acc - regular_int8_results['accuracy'],
        'qat_int8_drop': qat_acc - qat_int8_results['accuracy'],
        'qat_improvement': qat_int8_results['accuracy'] - regular_int8_results['accuracy'],
        'model_size_kb': qat_int8_results.get('model_size_kb', len(qat_tflite) / 1024),
        'qat_available': True,
        'qat_method': 'manual_noise_injection'
    }


def train_with_qat(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    qat_epochs: int = 10,
    batch_size: int = 64,
    output_dir: str = 'outputs',
    seed: int = 42
) -> Dict[str, Any]:
    """
    Complete QAT training pipeline with automatic fallback.
    
    Tries tfmot first, falls back to manual QAT if it fails.
    
    Args:
        model: Pre-trained Keras model
        X_train: Training data
        y_train: Training labels (integer indices)
        X_test: Test data
        y_test: Test labels (integer indices)
        qat_epochs: Epochs for QAT fine-tuning
        batch_size: Batch size
        output_dir: Output directory
        seed: Random seed
        
    Returns:
        Dictionary with results
    """
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    num_classes = len(np.unique(y_train))
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    # Evaluate original model
    original_loss, original_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Original model accuracy: {original_acc*100:.2f}%")
    
    # Try tfmot first
    if TFMOT_AVAILABLE:
        print("\nTrying tfmot QAT...")
        try:
            qat_model = apply_qat_to_model(model)
            print("tfmot QAT applied successfully!")
            
            # Compile
            qat_model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Split validation set
            val_split = int(0.1 * len(X_train))
            indices = np.random.permutation(len(X_train))
            val_idx, train_idx = indices[:val_split], indices[val_split:]
            
            X_val, y_val_cat = X_train[val_idx], y_train_cat[val_idx]
            X_train_qat, y_train_qat = X_train[train_idx], y_train_cat[train_idx]
            
            # Fine-tune
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=5,
                    restore_best_weights=True,
                    mode='max'
                )
            ]
            
            qat_model.fit(
                X_train_qat, y_train_qat,
                validation_data=(X_val, y_val_cat),
                epochs=qat_epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=0
            )
            
            # Evaluate and convert
            qat_loss, qat_acc = qat_model.evaluate(X_test, y_test_cat, verbose=0)
            print(f"QAT model accuracy (float): {qat_acc*100:.2f}%")
            
            # Convert to TFLite
            from .quantization import create_representative_dataset, TFLiteEvaluator
            
            os.makedirs(output_dir, exist_ok=True)
            rep_dataset = create_representative_dataset(X_train)
            
            converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = rep_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.float32
            converter.inference_output_type = tf.float32
            
            tflite_model = converter.convert()
            tflite_path = os.path.join(output_dir, 'model_qat_int8.tflite')
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)
            
            evaluator = TFLiteEvaluator(tflite_model)
            int8_results = evaluator.evaluate(X_test, y_test)
            
            # Get regular INT8 for comparison
            from .quantization import convert_to_tflite_int8
            regular_tflite_path = os.path.join(output_dir, 'model_int8_no_qat.tflite')
            regular_tflite = convert_to_tflite_int8(model, rep_dataset, regular_tflite_path)
            regular_evaluator = TFLiteEvaluator(regular_tflite)
            regular_int8_results = regular_evaluator.evaluate(X_test, y_test)
            
            print("\n" + "=" * 60)
            print("TFMOT QAT RESULTS")
            print("=" * 60)
            print(f"Original Float32:     {original_acc*100:.2f}%")
            print(f"QAT Float32:          {qat_acc*100:.2f}%")
            print(f"Regular INT8:         {regular_int8_results['accuracy']*100:.2f}%")
            print(f"QAT INT8:             {int8_results['accuracy']*100:.2f}%")
            print(f"QAT Improvement:      {(int8_results['accuracy'] - regular_int8_results['accuracy'])*100:+.2f}%")
            
            return {
                'original_accuracy': original_acc,
                'qat_float_accuracy': qat_acc,
                'regular_int8_accuracy': regular_int8_results['accuracy'],
                'qat_int8_accuracy': int8_results['accuracy'],
                'regular_int8_drop': original_acc - regular_int8_results['accuracy'],
                'qat_int8_drop': qat_acc - int8_results['accuracy'],
                'qat_improvement': int8_results['accuracy'] - regular_int8_results['accuracy'],
                'model_size_kb': len(tflite_model) / 1024,
                'qat_available': True,
                'qat_method': 'tfmot'
            }
            
        except Exception as e:
            print(f"tfmot QAT failed: {e}")
            print("Falling back to manual QAT...")
    else:
        print("tfmot not available, using manual QAT...")
    
    # Fallback to manual QAT
    return train_with_manual_qat(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        qat_epochs=qat_epochs,
        batch_size=batch_size,
        output_dir=output_dir,
        seed=seed
    )


def train_with_qat_multi_exit(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    qat_epochs: int = 10,
    batch_size: int = 64,
    output_dir: str = 'outputs',
    seed: int = 42,
    noise_scale: float = 0.01,
    exit_loss_weights: list = None
) -> Dict[str, Any]:
    """
    Manual QAT for multi-exit models using noise injection fine-tuning.
    
    Fine-tunes the full multi-exit model with quantization noise, then
    extracts each exit and quantizes to INT8 separately.
    
    Args:
        model: Pre-trained multi-exit Keras model (3 outputs)
        X_train: Training data
        y_train: Training labels (integer indices)
        X_test: Test data
        y_test: Test labels (integer indices)
        qat_epochs: Epochs for QAT fine-tuning
        batch_size: Batch size
        output_dir: Output directory
        seed: Random seed
        noise_scale: Scale of quantization noise
        exit_loss_weights: Loss weights per exit [exit1, exit2, exit3]
        
    Returns:
        Dictionary with per-exit QAT results
    """
    from .quantization import (
        convert_to_tflite_int8, create_representative_dataset,
        TFLiteEvaluator, extract_exit_model
    )
    
    if exit_loss_weights is None:
        exit_loss_weights = [0.3, 0.3, 0.4]
    
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    os.makedirs(output_dir, exist_ok=True)
    
    num_classes = len(np.unique(y_train))
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    num_exits = len(model.outputs)
    
    # Evaluate original multi-exit model
    y_test_dict = {f'exit{i+1}': y_test_cat for i in range(num_exits)}
    original_results = model.evaluate(X_test, y_test_dict, verbose=0)
    # Results order: total_loss, exit1_loss, exit2_loss, exit3_loss, exit1_acc, exit2_acc, exit3_acc
    original_accs = {f'exit{i+1}': original_results[num_exits + 1 + i] for i in range(num_exits)}
    
    print(f"\nOriginal multi-exit accuracies:")
    for name, acc in original_accs.items():
        print(f"  {name}: {acc*100:.2f}%")
    
    # Clone model for QAT fine-tuning
    print(f"\nFine-tuning multi-exit model for {qat_epochs} epochs with noise injection...")
    
    qat_model = tf.keras.models.clone_model(model)
    qat_model.set_weights(model.get_weights())
    
    # Compile with same multi-exit weighted loss
    qat_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss={f'exit{i+1}': 'categorical_crossentropy' for i in range(num_exits)},
        loss_weights={f'exit{i+1}': exit_loss_weights[i] for i in range(num_exits)},
        metrics={f'exit{i+1}': 'accuracy' for i in range(num_exits)}
    )
    
    # Split validation set
    val_split = int(0.1 * len(X_train))
    indices = np.random.permutation(len(X_train))
    val_idx, train_idx = indices[:val_split], indices[val_split:]
    
    X_val = X_train[val_idx]
    X_train_qat = X_train[train_idx]
    y_val_dict = {f'exit{i+1}': y_train_cat[val_idx] for i in range(num_exits)}
    y_train_dict = {f'exit{i+1}': y_train_cat[train_idx] for i in range(num_exits)}
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_exit3_accuracy',
            patience=5,
            restore_best_weights=True,
            mode='max'
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6
        ),
        QuantizationNoiseCallback(noise_scale=noise_scale)
    ]
    
    # Fine-tune
    qat_model.fit(
        X_train_qat, y_train_dict,
        validation_data=(X_val, y_val_dict),
        epochs=qat_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0
    )
    
    # Evaluate QAT model (float)
    qat_eval = qat_model.evaluate(X_test, y_test_dict, verbose=0)
    qat_accs = {f'exit{i+1}': qat_eval[num_exits + 1 + i] for i in range(num_exits)}
    
    print(f"\nQAT multi-exit accuracies (float):")
    for name, acc in qat_accs.items():
        print(f"  {name}: {acc*100:.2f}%")
    
    # Apply simulated quantization to weights
    print("\nApplying simulated weight quantization...")
    simulate_quantization_on_weights(qat_model, bits=8)
    
    # Extract each exit, quantize to INT8, evaluate
    results = {}
    rep_dataset = create_representative_dataset(X_train)
    
    for exit_idx in range(num_exits):
        exit_name = f'exit{exit_idx + 1}'
        print(f"\n--- QAT {exit_name.upper()} ---")
        
        # Extract exit from QAT model
        qat_exit_model = extract_exit_model(qat_model, exit_idx)
        
        # Also extract exit from original for baseline comparison
        orig_exit_model = extract_exit_model(model, exit_idx)
        
        # Regular INT8 (no QAT) for comparison
        reg_rep_dataset = create_representative_dataset(X_train)
        reg_path = os.path.join(output_dir, f'{exit_name}_int8_no_qat.tflite')
        reg_tflite = convert_to_tflite_int8(orig_exit_model, reg_rep_dataset, reg_path)
        reg_evaluator = TFLiteEvaluator(reg_tflite)
        reg_int8_acc = reg_evaluator.evaluate(X_test, y_test)['accuracy']
        
        # QAT INT8
        qat_rep_dataset = create_representative_dataset(X_train)
        qat_path = os.path.join(output_dir, f'{exit_name}_qat_int8.tflite')
        qat_tflite = convert_to_tflite_int8(qat_exit_model, qat_rep_dataset, qat_path)
        qat_evaluator = TFLiteEvaluator(qat_tflite)
        qat_int8_acc = qat_evaluator.evaluate(X_test, y_test)['accuracy']
        
        improvement = qat_int8_acc - reg_int8_acc
        print(f"  Regular INT8: {reg_int8_acc*100:.2f}%")
        print(f"  QAT INT8:     {qat_int8_acc*100:.2f}%")
        print(f"  Improvement:  {improvement*100:+.2f}%")
        
        results[exit_name] = {
            'original_float_accuracy': float(original_accs[exit_name]),
            'qat_float_accuracy': float(qat_accs[exit_name]),
            'regular_int8_accuracy': float(reg_int8_acc),
            'qat_int8_accuracy': float(qat_int8_acc),
            'regular_int8_drop': float(original_accs[exit_name] - reg_int8_acc),
            'qat_int8_drop': float(qat_accs[exit_name] - qat_int8_acc),
            'qat_improvement': float(improvement),
            'model_size_kb': float(len(qat_tflite) / 1024),
        }
    
    # Summary
    print("\n" + "=" * 70)
    print("MULTI-EXIT QAT SUMMARY")
    print("=" * 70)
    print(f"{'Exit':<8} {'Orig Float':>12} {'QAT Float':>12} {'Reg INT8':>12} {'QAT INT8':>12} {'Improve':>10}")
    print("-" * 70)
    for exit_name, r in results.items():
        print(f"{exit_name:<8} "
              f"{r['original_float_accuracy']*100:>11.2f}% "
              f"{r['qat_float_accuracy']*100:>11.2f}% "
              f"{r['regular_int8_accuracy']*100:>11.2f}% "
              f"{r['qat_int8_accuracy']*100:>11.2f}% "
              f"{r['qat_improvement']*100:>+9.2f}%")
    
    return results


if __name__ == '__main__':
    print("QAT Module Test")
    print("=" * 60)
    
    print(f"tfmot available: {TFMOT_AVAILABLE}")
    
    # Quick test with simulated data
    print("\nTesting manual QAT components...")
    
    # Create simple model
    model = keras.Sequential([
        keras.layers.Input(shape=(128, 6)),
        keras.layers.Conv1D(32, 3, padding='same', activation='relu'),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(6, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Test noise callback
    callback = QuantizationNoiseCallback(noise_scale=0.01)
    callback.set_model(model)
    
    # Get initial weights
    initial_weights = model.layers[1].get_weights()[0].copy()
    
    # Simulate epoch end
    callback.on_epoch_end(0)
    
    # Check weights changed
    new_weights = model.layers[1].get_weights()[0]
    diff = np.abs(new_weights - initial_weights).mean()
    print(f"Weight change after noise injection: {diff:.6f}")
    
    # Test simulate_quantization_on_weights
    simulate_quantization_on_weights(model, bits=8)
    print("Weight quantization simulation: OK")
    
    print("\n✓ Manual QAT components working!")
