"""
Validation Step 2: Attention Mechanism A/B Test

Tests whether the proposed lightweight temporal attention module
provides meaningful accuracy improvement over baseline.

Pass criteria: Consistent improvement (even 0.5-1% is meaningful)
Kill signal: Attention hurts accuracy or adds >50% latency with no gain
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, Model
from sklearn.metrics import accuracy_score
import time
from typing import Tuple, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.uci_har import load_uci_har, get_6channel_data


class TemporalAttention(layers.Layer):
    """
    Lightweight temporal attention for 1D time series.
    
    Learns to weight different time steps based on their importance
    for activity classification. Uses squeeze-excitation style mechanism
    but applied along the temporal dimension.
    """
    
    def __init__(self, reduction_ratio: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        # input_shape: (batch, time_steps, channels)
        time_steps = input_shape[1]
        channels = input_shape[2]
        
        reduced_dim = max(time_steps // self.reduction_ratio, 4)
        
        # Squeeze: global channel pooling
        # Excitation: FC layers to learn temporal importance
        self.fc1 = layers.Dense(reduced_dim, activation='relu')
        self.fc2 = layers.Dense(time_steps, activation='sigmoid')
        
        super().build(input_shape)
        
    def call(self, inputs):
        # inputs: (batch, time, channels)
        
        # Squeeze: Average across channels -> (batch, time)
        squeeze = tf.reduce_mean(inputs, axis=-1)
        
        # Excitation: Learn temporal importance
        excite = self.fc1(squeeze)  # (batch, reduced_dim)
        excite = self.fc2(excite)   # (batch, time)
        
        # Expand dims for broadcasting: (batch, time, 1)
        attention_weights = tf.expand_dims(excite, axis=-1)
        
        # Apply attention
        return inputs * attention_weights
    
    def get_config(self):
        config = super().get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config


class ChannelAttention(layers.Layer):
    """
    Lightweight channel attention (standard SE block).
    Can be combined with temporal attention.
    """
    
    def __init__(self, reduction_ratio: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        channels = input_shape[-1]
        reduced_dim = max(channels // self.reduction_ratio, 4)
        
        self.fc1 = layers.Dense(reduced_dim, activation='relu')
        self.fc2 = layers.Dense(channels, activation='sigmoid')
        
        super().build(input_shape)
        
    def call(self, inputs):
        # Global average pooling across time
        squeeze = tf.reduce_mean(inputs, axis=1)  # (batch, channels)
        
        # Excitation
        excite = self.fc1(squeeze)
        excite = self.fc2(excite)
        
        # Expand for broadcasting: (batch, 1, channels)
        attention_weights = tf.expand_dims(excite, axis=1)
        
        return inputs * attention_weights


def build_model_without_attention(input_shape, num_classes):
    """Baseline depthwise separable CNN without attention."""
    inputs = layers.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv1D(32, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 2
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 3
    x = layers.SeparableConv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Classification
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return Model(inputs, outputs, name='CNN_NoAttention')


def build_model_with_temporal_attention(input_shape, num_classes):
    """CNN with temporal attention after each block."""
    inputs = layers.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv1D(32, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4, name='temp_att_1')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 2
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4, name='temp_att_2')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 3
    x = layers.SeparableConv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4, name='temp_att_3')(x)
    
    # Classification
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return Model(inputs, outputs, name='CNN_TemporalAttention')


def build_model_with_channel_attention(input_shape, num_classes):
    """CNN with channel attention (SE blocks)."""
    inputs = layers.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv1D(32, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = ChannelAttention(reduction_ratio=4, name='ch_att_1')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 2
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = ChannelAttention(reduction_ratio=4, name='ch_att_2')(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 3
    x = layers.SeparableConv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = ChannelAttention(reduction_ratio=4, name='ch_att_3')(x)
    
    # Classification
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return Model(inputs, outputs, name='CNN_ChannelAttention')


def build_model_with_dual_attention(input_shape, num_classes):
    """CNN with both temporal and channel attention."""
    inputs = layers.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv1D(32, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4)(x)
    x = ChannelAttention(reduction_ratio=4)(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 2
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4)(x)
    x = ChannelAttention(reduction_ratio=4)(x)
    x = layers.MaxPooling1D(2)(x)
    
    # Block 3
    x = layers.SeparableConv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = TemporalAttention(reduction_ratio=4)(x)
    x = ChannelAttention(reduction_ratio=4)(x)
    
    # Classification
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return Model(inputs, outputs, name='CNN_DualAttention')


def measure_inference_time(model, input_shape, n_runs: int = 100) -> float:
    """Measure average inference time in milliseconds."""
    dummy_input = np.random.randn(1, *input_shape).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        model.predict(dummy_input, verbose=0)
    
    # Measure
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict(dummy_input, verbose=0)
        times.append((time.perf_counter() - start) * 1000)  # Convert to ms
    
    return np.mean(times), np.std(times)


def train_and_evaluate(model, X_train, y_train, X_test, y_test, 
                       num_classes, epochs=30) -> dict:
    """Train model and return evaluation metrics."""
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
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
    _, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    
    # Measure inference time
    input_shape = X_train.shape[1:]
    inf_time_mean, inf_time_std = measure_inference_time(model, input_shape)
    
    return {
        'accuracy': test_acc,
        'params': model.count_params(),
        'epochs_trained': len(history.history['loss']),
        'inference_time_ms': inf_time_mean,
        'inference_time_std': inf_time_std,
        'best_val_acc': max(history.history['val_accuracy'])
    }


def run_ab_test(n_runs: int = 3, epochs: int = 30, base_seed: int = 42):
    """
    Run A/B test comparing attention variants.
    
    Args:
        n_runs: Number of runs for each configuration (for statistical significance)
        epochs: Training epochs per run
        base_seed: Base random seed (each run uses base_seed + run_number)
    """
    print("=" * 70)
    print("VALIDATION STEP 2: Attention Mechanism A/B Test")
    print(f"Base random seed: {base_seed}")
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
    
    # Model builders
    model_configs = {
        'No Attention': build_model_without_attention,
        'Temporal Attention': build_model_with_temporal_attention,
        'Channel Attention': build_model_with_channel_attention,
        'Dual Attention': build_model_with_dual_attention,
    }
    
    results = {name: [] for name in model_configs}
    
    print(f"\nRunning {n_runs} trials for each configuration...")
    print(f"Training epochs: {epochs}")
    print("-" * 70)
    
    for run in range(n_runs):
        print(f"\n--- Run {run + 1}/{n_runs} ---")
        
        # Set seed for reproducibility within run
        tf.random.set_seed(42 + run)
        np.random.seed(42 + run)
        
        for name, builder in model_configs.items():
            print(f"  Training {name}...", end=" ", flush=True)
            
            model = builder(input_shape, num_classes)
            metrics = train_and_evaluate(
                model, X_train, y_train, X_test, y_test,
                num_classes, epochs=epochs
            )
            results[name].append(metrics)
            
            print(f"Acc: {metrics['accuracy']*100:.2f}%, "
                  f"Params: {metrics['params']:,}, "
                  f"Inf: {metrics['inference_time_ms']:.2f}ms")
            
            # Clear session to free memory
            keras.backend.clear_session()
    
    # Aggregate results
    print("\n" + "=" * 70)
    print("AGGREGATED RESULTS")
    print("=" * 70)
    
    summary = {}
    for name in model_configs:
        accs = [r['accuracy'] for r in results[name]]
        params = results[name][0]['params']
        inf_times = [r['inference_time_ms'] for r in results[name]]
        
        summary[name] = {
            'mean_acc': np.mean(accs),
            'std_acc': np.std(accs),
            'min_acc': np.min(accs),
            'max_acc': np.max(accs),
            'params': params,
            'mean_inf_time': np.mean(inf_times),
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")
        print(f"  Range: [{np.min(accs)*100:.2f}%, {np.max(accs)*100:.2f}%]")
        print(f"  Parameters: {params:,}")
        print(f"  Inference: {np.mean(inf_times):.2f}ms ± {np.std(inf_times):.2f}ms")
    
    # Comparison with baseline
    baseline_acc = summary['No Attention']['mean_acc']
    baseline_params = summary['No Attention']['params']
    baseline_inf = summary['No Attention']['mean_inf_time']
    
    print("\n" + "=" * 70)
    print("COMPARISON VS BASELINE (No Attention)")
    print("=" * 70)
    
    for name in ['Temporal Attention', 'Channel Attention', 'Dual Attention']:
        acc_diff = summary[name]['mean_acc'] - baseline_acc
        param_ratio = summary[name]['params'] / baseline_params
        inf_ratio = summary[name]['mean_inf_time'] / baseline_inf
        
        print(f"\n{name}:")
        print(f"  Accuracy change: {acc_diff*100:+.2f}%")
        print(f"  Parameter overhead: {(param_ratio-1)*100:+.1f}%")
        print(f"  Inference overhead: {(inf_ratio-1)*100:+.1f}%")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VALIDATION VERDICT")
    print("=" * 70)
    
    # Find best attention mechanism
    best_name = max(
        ['Temporal Attention', 'Channel Attention', 'Dual Attention'],
        key=lambda n: summary[n]['mean_acc']
    )
    best_improvement = summary[best_name]['mean_acc'] - baseline_acc
    best_overhead = summary[best_name]['mean_inf_time'] / baseline_inf - 1
    
    if best_improvement > 0.005:  # >0.5% improvement
        if best_overhead < 0.5:  # <50% latency overhead
            verdict = "PASS"
            recommendation = f"Use {best_name} - provides {best_improvement*100:.2f}% improvement"
        else:
            verdict = "MARGINAL"
            recommendation = f"{best_name} improves accuracy but latency overhead is high ({best_overhead*100:.1f}%)"
    elif best_improvement > 0:
        verdict = "MARGINAL"
        recommendation = "Small improvement - consider simpler architecture"
    else:
        verdict = "FAIL"
        recommendation = "Attention does not help - use baseline CNN"
    
    print(f"\n{verdict}: {recommendation}")
    
    return results, summary


if __name__ == "__main__":
    results, summary = run_ab_test(n_runs=3, epochs=30)
