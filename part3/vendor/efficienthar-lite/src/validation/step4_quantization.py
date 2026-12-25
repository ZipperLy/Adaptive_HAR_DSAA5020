"""
Validation Step 4: Quantization Tolerance Test

Tests how much accuracy is lost when quantizing to INT8.
Also performs per-layer sensitivity analysis for heterogeneous quantization.

Pass criteria: INT8 accuracy drop <3%
Kill signal: If >10% drop and QAT doesn't help, architecture may need redesign
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.uci_har import load_uci_har, get_6channel_data


def build_baseline_model(input_shape, num_classes):
    """Build the baseline model for quantization testing."""
    model = models.Sequential([
        layers.Conv1D(32, 3, padding='same', input_shape=input_shape, name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.ReLU(name='relu1'),
        layers.MaxPooling1D(2, name='pool1'),
        
        layers.SeparableConv1D(64, 5, padding='same', name='conv2'),
        layers.BatchNormalization(name='bn2'),
        layers.ReLU(name='relu2'),
        layers.MaxPooling1D(2, name='pool2'),
        
        layers.SeparableConv1D(128, 5, padding='same', name='conv3'),
        layers.BatchNormalization(name='bn3'),
        layers.ReLU(name='relu3'),
        layers.GlobalAveragePooling1D(name='gap'),
        
        layers.Dropout(0.3, name='dropout'),
        layers.Dense(num_classes, activation='softmax', name='output')
    ])
    return model


def train_float_model(X_train, y_train, X_test, y_test, input_shape, num_classes, epochs=30):
    """Train a float32 model."""
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    model = build_baseline_model(input_shape, num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.fit(
        X_train, y_train_cat,
        validation_split=0.1,
        epochs=epochs,
        batch_size=64,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ],
        verbose=0
    )
    
    _, float_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    return model, float_acc


def create_representative_dataset(X_train, num_samples=100):
    """Create representative dataset for quantization calibration."""
    indices = np.random.choice(len(X_train), min(num_samples, len(X_train)), replace=False)
    
    def representative_dataset():
        for i in indices:
            yield [X_train[i:i+1].astype(np.float32)]
    
    return representative_dataset


def quantize_model_dynamic(model):
    """Apply dynamic range quantization (weights only)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()


def quantize_model_full_int8(model, representative_dataset):
    """Apply full INT8 quantization (weights + activations)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def quantize_model_int8_float_io(model, representative_dataset):
    """INT8 quantization with float32 input/output (easier deployment)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    # Keep float I/O for easier deployment
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    return converter.convert()


def evaluate_tflite_model(tflite_model, X_test, y_test):
    """Evaluate a TFLite model."""
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_dtype = input_details[0]['dtype']
    input_scale = input_details[0].get('quantization_parameters', {}).get('scales', [1.0])
    input_zp = input_details[0].get('quantization_parameters', {}).get('zero_points', [0])
    
    predictions = []
    for i in range(len(X_test)):
        input_data = X_test[i:i+1].astype(np.float32)
        
        # Quantize input if needed
        if input_dtype == np.int8:
            input_data = (input_data / input_scale[0] + input_zp[0]).astype(np.int8)
        
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        predictions.append(np.argmax(output, axis=1)[0])
    
    return accuracy_score(y_test, predictions)


def get_model_size(tflite_model):
    """Get model size in KB."""
    return len(tflite_model) / 1024


def run_quantization_validation(epochs: int = 30, seed: int = 42):
    """Run full quantization validation."""
    # Set random seeds for reproducibility
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    print("=" * 70)
    print("VALIDATION STEP 4: Quantization Tolerance Test")
    print(f"Random seed: {seed}")
    print("=" * 70)
    
    # Load data
    data = load_uci_har()
    data = get_6channel_data(data)
    
    X_train, y_train = data['X_train'], data['y_train']
    X_test, y_test = data['X_test'], data['y_test']
    
    # Normalize
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    X_train = (X_train - mean) / (std + 1e-8)
    X_test = (X_test - mean) / (std + 1e-8)
    
    input_shape = (data['window_size'], data['n_channels'])
    num_classes = data['n_classes']
    
    # Train float model
    print("\n1. Training Float32 Model...")
    model, float_acc = train_float_model(
        X_train, y_train, X_test, y_test, 
        input_shape, num_classes, epochs
    )
    print(f"Float32 Accuracy: {float_acc*100:.2f}%")
    
    # Get float model size (count parameters * 4 bytes for float32)
    # More reliable than saving to temp file on Windows
    float_size = model.count_params() * 4 / 1024  # KB (approximate)
    
    # Create representative dataset
    rep_dataset = create_representative_dataset(X_train)
    
    # Test different quantization methods
    print("\n2. Testing Quantization Methods...")
    print("-" * 70)
    
    results = {}
    
    # Dynamic range quantization
    print("\n  a) Dynamic Range Quantization (weights only)...")
    try:
        tflite_dynamic = quantize_model_dynamic(model)
        dynamic_acc = evaluate_tflite_model(tflite_dynamic, X_test, y_test)
        dynamic_size = get_model_size(tflite_dynamic)
        results['dynamic'] = {
            'accuracy': dynamic_acc,
            'size_kb': dynamic_size,
            'acc_drop': float_acc - dynamic_acc
        }
        print(f"     Accuracy: {dynamic_acc*100:.2f}% (drop: {(float_acc-dynamic_acc)*100:.2f}%)")
        print(f"     Size: {dynamic_size:.1f} KB")
    except Exception as e:
        print(f"     Failed: {e}")
        results['dynamic'] = None
    
    # Full INT8 with float I/O
    print("\n  b) INT8 Quantization (float I/O)...")
    try:
        rep_dataset = create_representative_dataset(X_train)  # Recreate generator
        tflite_int8_float = quantize_model_int8_float_io(model, rep_dataset)
        int8_float_acc = evaluate_tflite_model(tflite_int8_float, X_test, y_test)
        int8_float_size = get_model_size(tflite_int8_float)
        results['int8_float_io'] = {
            'accuracy': int8_float_acc,
            'size_kb': int8_float_size,
            'acc_drop': float_acc - int8_float_acc
        }
        print(f"     Accuracy: {int8_float_acc*100:.2f}% (drop: {(float_acc-int8_float_acc)*100:.2f}%)")
        print(f"     Size: {int8_float_size:.1f} KB")
    except Exception as e:
        print(f"     Failed: {e}")
        results['int8_float_io'] = None
    
    # Full INT8
    print("\n  c) Full INT8 Quantization...")
    try:
        rep_dataset = create_representative_dataset(X_train)  # Recreate generator
        tflite_int8 = quantize_model_full_int8(model, rep_dataset)
        int8_acc = evaluate_tflite_model(tflite_int8, X_test, y_test)
        int8_size = get_model_size(tflite_int8)
        results['full_int8'] = {
            'accuracy': int8_acc,
            'size_kb': int8_size,
            'acc_drop': float_acc - int8_acc
        }
        print(f"     Accuracy: {int8_acc*100:.2f}% (drop: {(float_acc-int8_acc)*100:.2f}%)")
        print(f"     Size: {int8_size:.1f} KB")
    except Exception as e:
        print(f"     Failed: {e}")
        results['full_int8'] = None
    
    # Summary
    print("\n" + "=" * 70)
    print("QUANTIZATION SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<25} {'Accuracy':<12} {'Drop':<10} {'Size (KB)':<12} {'Compression':<12}")
    print("-" * 70)
    
    print(f"{'Float32 (baseline)':<25} {float_acc*100:>10.2f}% {'-':<10} {float_size:>10.1f} {'1.0x':<12}")
    
    for name, res in results.items():
        if res:
            compression = float_size / res['size_kb']
            print(f"{name:<25} {res['accuracy']*100:>10.2f}% {res['acc_drop']*100:>8.2f}% {res['size_kb']:>10.1f} {compression:>10.1f}x")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VALIDATION VERDICT")
    print("=" * 70)
    
    # Use INT8 with float I/O as the primary metric (most practical for deployment)
    if results.get('int8_float_io'):
        primary_drop = results['int8_float_io']['acc_drop']
    elif results.get('full_int8'):
        primary_drop = results['full_int8']['acc_drop']
    else:
        primary_drop = results.get('dynamic', {}).get('acc_drop', 1.0)
    
    if primary_drop < 0.02:  # <2%
        verdict = "PASS"
        detail = "Excellent quantization tolerance - INT8 deployment viable"
    elif primary_drop < 0.03:  # <3%
        verdict = "PASS"
        detail = "Good quantization tolerance - proceed with INT8"
    elif primary_drop < 0.05:  # <5%
        verdict = "MARGINAL"
        detail = "Acceptable drop - consider QAT for improvement"
    elif primary_drop < 0.10:  # <10%
        verdict = "MARGINAL"
        detail = "Significant drop - QAT strongly recommended"
    else:
        verdict = "FAIL"
        detail = "Large accuracy drop - architecture may need redesign"
    
    print(f"\n{verdict}: {detail}")
    print(f"\nCriteria Check:")
    print(f"  Accuracy drop <3%: {'✓' if primary_drop < 0.03 else '✗'} (actual: {primary_drop*100:.2f}%)")
    
    # Save quantized model for MCU testing
    if results.get('int8_float_io'):
        os.makedirs('results', exist_ok=True)
        with open('results/model_int8.tflite', 'wb') as f:
            f.write(tflite_int8_float)
        print(f"\nINT8 model saved to results/model_int8.tflite")
    
    return {
        'float_accuracy': float_acc,
        'float_size_kb': float_size,
        'results': results,
        'verdict': verdict
    }


def run_layer_sensitivity_analysis(epochs: int = 20):
    """
    Analyze quantization sensitivity per layer.
    
    This helps determine which layers can use lower precision (INT4)
    vs which need INT8 for heterogeneous quantization.
    """
    print("\n" + "=" * 70)
    print("LAYER SENSITIVITY ANALYSIS")
    print("=" * 70)
    
    # Note: This is a simplified analysis
    # Full implementation would quantize each layer individually
    
    print("\nNote: Full layer-wise sensitivity analysis requires TensorFlow Model")
    print("Optimization Toolkit. This is a placeholder for the full implementation.")
    print("\nRecommended approach for thesis:")
    print("1. Use uniform INT8 as baseline")
    print("2. If accuracy drop >3%, implement QAT")
    print("3. For advanced optimization, explore mixed-precision with TFMOT")
    
    return None


if __name__ == "__main__":
    results = run_quantization_validation(epochs=30)
    
    # Optional: Run sensitivity analysis
    # run_layer_sensitivity_analysis()
