"""
Quantization utilities for EfficientHAR-Lite.

Validated findings (18 configurations, 3 datasets):
- Dynamic range quantization: <0.5% accuracy drop, 1.9x compression — RECOMMENDED
- Full INT8 (float I/O): Dataset-dependent, 2.7-3.6% drop on UCI-HAR, <0.5% on MHEALTH/PAMAP2
- Full INT8 (int8 I/O): >10% accuracy drop — NOT RECOMMENDED
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Callable, Optional, Tuple, Dict, Any
from pathlib import Path


def create_representative_dataset(
    X_train: np.ndarray,
    num_samples: int = 100
) -> Callable:
    """
    Create a representative dataset generator for quantization calibration.
    
    Args:
        X_train: Training data
        num_samples: Number of samples to use for calibration
        
    Returns:
        Generator function for TFLite converter
    """
    indices = np.random.choice(
        len(X_train), 
        min(num_samples, len(X_train)), 
        replace=False
    )
    
    def representative_dataset():
        for i in indices:
            yield [X_train[i:i+1].astype(np.float32)]
    
    return representative_dataset


def convert_to_tflite_dynamic(
    model: keras.Model,
    output_path: Optional[str] = None
) -> bytes:
    """
    Convert model to TFLite with dynamic range quantization.
    
    This quantizes weights only (smallest size, some accuracy loss).
    
    Args:
        model: Keras model
        output_path: Path to save TFLite model
        
    Returns:
        TFLite model bytes
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved dynamic quantized model to {output_path}")
    
    return tflite_model


def convert_to_tflite_int8(
    model: keras.Model,
    representative_dataset: Callable,
    output_path: Optional[str] = None,
    full_int8: bool = False
) -> bytes:
    """
    Convert model to TFLite with INT8 quantization.
    
    Note: Dynamic range quantization (convert_to_tflite_dynamic) is recommended
    for deployment due to near-lossless accuracy. Use INT8 when full integer
    inference is required by the target hardware.
    
    Args:
        model: Keras model
        representative_dataset: Generator function for calibration
        output_path: Path to save TFLite model
        full_int8: Whether to use full INT8 I/O (not recommended)
        
    Returns:
        TFLite model bytes
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
    if full_int8:
        # Full INT8 - NOT RECOMMENDED based on validation
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        print("WARNING: Full INT8 quantization may cause >10% accuracy drop!")
    else:
        # INT8 with float I/O - RECOMMENDED
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
    
    tflite_model = converter.convert()
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved INT8 quantized model to {output_path}")
    
    return tflite_model


def convert_to_tflite_float16(
    model: keras.Model,
    output_path: Optional[str] = None
) -> bytes:
    """
    Convert model to TFLite with float16 quantization.
    
    Smaller than float32, minimal accuracy loss, but not as small as INT8.
    May not be supported on all MCUs.
    
    Args:
        model: Keras model
        output_path: Path to save TFLite model
        
    Returns:
        TFLite model bytes
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    
    tflite_model = converter.convert()
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved float16 quantized model to {output_path}")
    
    return tflite_model


class TFLiteEvaluator:
    """
    Evaluate TFLite models on test data.
    """
    
    def __init__(self, tflite_model: bytes):
        """
        Initialize evaluator with TFLite model.
        
        Args:
            tflite_model: TFLite model bytes or path to .tflite file
        """
        if isinstance(tflite_model, (str, Path)):
            with open(tflite_model, 'rb') as f:
                tflite_model = f.read()
        
        self.interpreter = tf.lite.Interpreter(model_content=tflite_model)
        try:
            self.interpreter.allocate_tensors()
        except RuntimeError as e:
            if 'XNNPACK' in str(e):
                # XNNPACK delegate can't handle certain quantized op patterns
                # (e.g. nested attention layers). Retry without XNNPACK.
                self.interpreter = tf.lite.Interpreter(
                    model_content=tflite_model,
                    experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
                )
                self.interpreter.allocate_tensors()
            else:
                raise
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Check input type for quantization
        self.input_dtype = self.input_details[0]['dtype']
        
        # Get quantization parameters (may be empty for non-quantized models)
        quant_params = self.input_details[0].get('quantization_parameters', {})
        scales = quant_params.get('scales', np.array([]))
        zero_points = quant_params.get('zero_points', np.array([]))
        
        # Use default values if quantization params are empty
        self.input_scale = scales[0] if len(scales) > 0 else 1.0
        self.input_zero_point = zero_points[0] if len(zero_points) > 0 else 0
    
    def predict_single(self, x: np.ndarray) -> np.ndarray:
        """
        Run inference on a single sample.
        
        Args:
            x: Single input (window_size, channels)
            
        Returns:
            Output probabilities
        """
        # Add batch dimension and convert type
        input_data = np.expand_dims(x, axis=0).astype(np.float32)
        
        # Quantize input if needed
        if self.input_dtype == np.int8:
            input_data = (
                input_data / self.input_scale + self.input_zero_point
            ).astype(np.int8)
        
        self.interpreter.set_tensor(
            self.input_details[0]['index'], 
            input_data
        )
        self.interpreter.invoke()
        
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        return output[0]
    
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Run inference on a batch (one sample at a time).
        
        Args:
            X: Batch of inputs (batch_size, window_size, channels)
            
        Returns:
            Output predictions (class indices)
        """
        predictions = []
        for i in range(len(X)):
            probs = self.predict_single(X[i])
            predictions.append(np.argmax(probs))
        return np.array(predictions)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model accuracy.
        
        Args:
            X_test: Test data
            y_test: Test labels (integer class indices)
            
        Returns:
            Dictionary with accuracy
        """
        predictions = self.predict_batch(X_test)
        accuracy = np.mean(predictions == y_test)
        return {'accuracy': accuracy}
    
    def measure_inference_time(
        self,
        input_shape: Tuple[int, int],
        n_runs: int = 100
    ) -> Tuple[float, float]:
        """
        Measure inference time.
        
        Args:
            input_shape: (window_size, channels)
            n_runs: Number of runs to average
            
        Returns:
            Tuple of (mean_ms, std_ms)
        """
        import time
        
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        # Warmup
        for _ in range(10):
            self.predict_single(dummy_input)
        
        # Measure
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            self.predict_single(dummy_input)
            times.append((time.perf_counter() - start) * 1000)
        
        return np.mean(times), np.std(times)


def get_model_size(tflite_model: bytes) -> float:
    """Get model size in KB."""
    return len(tflite_model) / 1024


def quantize_and_evaluate(
    model: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = 'models'
) -> Dict[str, Any]:
    """
    Quantize model and evaluate all variants.
    
    Args:
        model: Trained Keras model
        X_train: Training data for calibration
        X_test: Test data
        y_test: Test labels
        output_dir: Directory to save models
        
    Returns:
        Dictionary with results for each quantization method
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Get float32 baseline accuracy
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    float32_acc = np.mean(y_pred == y_test)
    
    results = {
        'float32': {
            'accuracy': float32_acc,
            'params': model.count_params(),
            'size_kb': model.count_params() * 4 / 1024,  # Approximate
        }
    }
    
    # Dynamic range quantization
    print("\nConverting to dynamic range quantization...")
    tflite_dynamic = convert_to_tflite_dynamic(
        model, 
        os.path.join(output_dir, 'model_dynamic.tflite')
    )
    evaluator = TFLiteEvaluator(tflite_dynamic)
    dyn_acc = evaluator.evaluate(X_test, y_test)['accuracy']
    results['dynamic'] = {
        'accuracy': dyn_acc,
        'accuracy_drop': float32_acc - dyn_acc,
        'size_kb': get_model_size(tflite_dynamic),
    }
    
    # INT8 with float I/O
    print("\nConverting to INT8 (float I/O)...")
    rep_dataset = create_representative_dataset(X_train)
    tflite_int8 = convert_to_tflite_int8(
        model,
        rep_dataset,
        os.path.join(output_dir, 'model_int8.tflite'),
        full_int8=False
    )
    evaluator = TFLiteEvaluator(tflite_int8)
    int8_acc = evaluator.evaluate(X_test, y_test)['accuracy']
    results['int8'] = {
        'accuracy': int8_acc,
        'accuracy_drop': float32_acc - int8_acc,
        'size_kb': get_model_size(tflite_int8),
    }
    
    # Print summary
    print("\n" + "=" * 60)
    print("QUANTIZATION RESULTS")
    print("=" * 60)
    print(f"{'Method':<20} {'Accuracy':<12} {'Drop':<10} {'Size (KB)':<12}")
    print("-" * 60)
    
    for name, res in results.items():
        drop_str = f"{res.get('accuracy_drop', 0)*100:.2f}%" if 'accuracy_drop' in res else '-'
        print(f"{name:<20} {res['accuracy']*100:.2f}%      {drop_str:<10} {res['size_kb']:.1f}")
    
    return results


def generate_c_header(
    tflite_path: str,
    output_path: str,
    variable_name: str = 'model_tflite'
) -> str:
    """
    Generate C header file from TFLite model for MCU deployment.
    
    Args:
        tflite_path: Path to .tflite file
        output_path: Path to save .h file
        variable_name: Name of the C array variable
        
    Returns:
        Path to generated header file
    """
    with open(tflite_path, 'rb') as f:
        model_bytes = f.read()
    
    # Generate C array
    hex_array = ', '.join(f'0x{b:02x}' for b in model_bytes)
    
    header_content = f"""// Auto-generated TFLite model header
// Model size: {len(model_bytes)} bytes ({len(model_bytes)/1024:.2f} KB)

#ifndef {variable_name.upper()}_H
#define {variable_name.upper()}_H

const unsigned char {variable_name}[] = {{
    {hex_array}
}};

const unsigned int {variable_name}_len = {len(model_bytes)};

#endif // {variable_name.upper()}_H
"""
    
    with open(output_path, 'w') as f:
        f.write(header_content)
    
    print(f"Generated C header: {output_path}")
    return output_path


def extract_exit_model(
    multi_exit_model: keras.Model,
    exit_index: int
) -> keras.Model:
    """
    Extract a single-exit model from a multi-exit model.
    
    Args:
        multi_exit_model: Multi-exit model with multiple outputs
        exit_index: Which exit to extract (0, 1, or 2 for exit1, exit2, exit3)
        
    Returns:
        Single-output model for the specified exit
    """
    # Get the input
    inputs = multi_exit_model.input
    
    # Get the specified exit output
    outputs = multi_exit_model.outputs[exit_index]
    
    # Create new model
    exit_model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f'exit{exit_index + 1}_model'
    )
    
    return exit_model


def quantize_multi_exit_model(
    model: keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = 'tflite',
    num_calibration_samples: int = 100
) -> Dict[str, Any]:
    """
    Quantize a multi-exit model by extracting and quantizing each exit separately.
    
    Args:
        model: Multi-exit model with 3 outputs
        X_train: Training data for calibration
        X_test: Test data for evaluation
        y_test: Test labels
        output_dir: Directory to save quantized models
        num_calibration_samples: Number of samples for calibration
        
    Returns:
        Dictionary with quantization results for each exit
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    num_exits = len(model.outputs)
    
    print(f"\nQuantizing multi-exit model ({num_exits} exits)...")
    
    for exit_idx in range(num_exits):
        exit_name = f'exit{exit_idx + 1}'
        print(f"\n--- {exit_name.upper()} ---")
        
        # Extract exit model
        exit_model = extract_exit_model(model, exit_idx)
        
        # Evaluate float model
        y_pred = exit_model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        float_acc = np.mean(y_pred_classes == y_test)
        print(f"Float32 accuracy: {float_acc*100:.2f}%")
        
        # Create representative dataset
        rep_dataset = create_representative_dataset(X_train, num_calibration_samples)
        
        # Dynamic quantization
        dynamic_path = os.path.join(output_dir, f'{exit_name}_dynamic.tflite')
        dynamic_tflite = convert_to_tflite_dynamic(exit_model, dynamic_path)
        
        dynamic_evaluator = TFLiteEvaluator(dynamic_tflite)
        dynamic_results = dynamic_evaluator.evaluate(X_test, y_test)
        print(f"Dynamic INT8 accuracy: {dynamic_results['accuracy']*100:.2f}%")
        
        # INT8 with float I/O
        int8_path = os.path.join(output_dir, f'{exit_name}_int8.tflite')
        int8_tflite = convert_to_tflite_int8(exit_model, rep_dataset, int8_path)
        
        int8_evaluator = TFLiteEvaluator(int8_tflite)
        int8_results = int8_evaluator.evaluate(X_test, y_test)
        print(f"INT8 accuracy: {int8_results['accuracy']*100:.2f}% (drop: {(float_acc - int8_results['accuracy'])*100:.2f}%)")
        
        results[exit_name] = {
            'float32': {
                'accuracy': float_acc,
                'params': exit_model.count_params()
            },
            'dynamic': {
                'accuracy': dynamic_results['accuracy'],
                'accuracy_drop': float_acc - dynamic_results['accuracy'],
                'size_kb': dynamic_results.get('model_size_kb', len(dynamic_tflite) / 1024)
            },
            'int8': {
                'accuracy': int8_results['accuracy'],
                'accuracy_drop': float_acc - int8_results['accuracy'],
                'size_kb': int8_results.get('model_size_kb', len(int8_tflite) / 1024)
            }
        }
    
    # Print summary
    print("\n" + "=" * 60)
    print("MULTI-EXIT QUANTIZATION SUMMARY")
    print("=" * 60)
    print(f"{'Exit':<10} {'Float32':>10} {'INT8':>10} {'Drop':>10} {'Size(KB)':>10}")
    print("-" * 52)
    for exit_name, r in results.items():
        print(f"{exit_name:<10} {r['float32']['accuracy']*100:>9.2f}% {r['int8']['accuracy']*100:>9.2f}% {r['int8']['accuracy_drop']*100:>+9.2f}% {r['int8']['size_kb']:>10.1f}")
    
    return results


if __name__ == '__main__':
    # Quick test
    from liteattcnn import create_model
    
    # Create a test model
    model = create_model((128, 6), 6, config='default', multi_exit=False)
    
    # Generate some dummy data
    X_train = np.random.randn(100, 128, 6).astype(np.float32)
    X_test = np.random.randn(50, 128, 6).astype(np.float32)
    y_test = np.random.randint(0, 6, 50)
    
    # Test quantization
    print("Testing quantization pipeline...")
    results = quantize_and_evaluate(
        model, X_train, X_test, y_test, 
        output_dir='test_models'
    )
    
    print("\nQuantization test completed!")
