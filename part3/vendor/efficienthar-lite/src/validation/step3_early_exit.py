"""
Validation Step 3: Early-Exit Feasibility Test

Tests whether early layers have sufficient discriminative power
for meaningful early-exit savings.

Pass criteria: Exit 1 achieves >70%, Exit 2 achieves >85%
Kill signal: If Exit 1 is <60%, early-exit won't provide meaningful savings
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.uci_har import load_uci_har, get_6channel_data


def build_multi_exit_model(input_shape, num_classes):
    """
    Build a model with classification probes at different depths.
    
    Architecture:
    - Block 1 -> Exit 1 (early)
    - Block 2 -> Exit 2 (mid)
    - Block 3 -> Exit 3 (final)
    
    Improved: Added hidden layers to exit classifiers for more capacity.
    """
    inputs = layers.Input(shape=input_shape)
    
    # ==================== Block 1 ====================
    x = layers.Conv1D(32, 3, padding='same', name='block1_conv')(inputs)
    x = layers.BatchNormalization(name='block1_bn')(x)
    x = layers.ReLU(name='block1_relu')(x)
    x = layers.MaxPooling1D(2, name='block1_pool')(x)
    
    # Exit 1: Classification from shallow features (improved with hidden layer)
    exit1_feat = layers.GlobalAveragePooling1D(name='exit1_gap')(x)
    exit1_hidden = layers.Dense(32, activation='relu', name='exit1_hidden')(exit1_feat)
    exit1_hidden = layers.Dropout(0.2, name='exit1_dropout')(exit1_hidden)
    exit1 = layers.Dense(num_classes, activation='softmax', name='exit1')(exit1_hidden)
    
    # ==================== Block 2 ====================
    x = layers.SeparableConv1D(64, 5, padding='same', name='block2_conv')(x)
    x = layers.BatchNormalization(name='block2_bn')(x)
    x = layers.ReLU(name='block2_relu')(x)
    x = layers.MaxPooling1D(2, name='block2_pool')(x)
    
    # Exit 2: Classification from mid-level features (improved with hidden layer)
    exit2_feat = layers.GlobalAveragePooling1D(name='exit2_gap')(x)
    exit2_hidden = layers.Dense(64, activation='relu', name='exit2_hidden')(exit2_feat)
    exit2_hidden = layers.Dropout(0.2, name='exit2_dropout')(exit2_hidden)
    exit2 = layers.Dense(num_classes, activation='softmax', name='exit2')(exit2_hidden)
    
    # ==================== Block 3 ====================
    x = layers.SeparableConv1D(128, 5, padding='same', name='block3_conv')(x)
    x = layers.BatchNormalization(name='block3_bn')(x)
    x = layers.ReLU(name='block3_relu')(x)
    
    # Exit 3 (Final): Full model prediction
    exit3_feat = layers.GlobalAveragePooling1D(name='exit3_gap')(x)
    exit3_feat = layers.Dropout(0.3, name='exit3_dropout')(exit3_feat)
    exit3 = layers.Dense(num_classes, activation='softmax', name='exit3')(exit3_feat)
    
    model = Model(inputs, [exit1, exit2, exit3], name='MultiExitCNN')
    return model


def build_single_exit_models(input_shape, num_classes):
    """Build separate models equivalent to each exit depth for comparison."""
    models = {}
    
    # Exit 1 equivalent (1 block)
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(32, 3, padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    models['1_block'] = Model(inp, out, name='CNN_1Block')
    
    # Exit 2 equivalent (2 blocks)
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(32, 3, padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    models['2_block'] = Model(inp, out, name='CNN_2Block')
    
    # Exit 3 equivalent (3 blocks)
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(32, 3, padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.SeparableConv1D(64, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.SeparableConv1D(128, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    models['3_block'] = Model(inp, out, name='CNN_3Block')
    
    return models


class JointExitTrainer:
    """Trainer for multi-exit model with joint loss."""
    
    def __init__(self, model, loss_weights=[0.3, 0.3, 0.4]):
        self.model = model
        self.loss_weights = loss_weights
        
    def compile(self, learning_rate=0.001):
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss={
                'exit1': 'categorical_crossentropy',
                'exit2': 'categorical_crossentropy',
                'exit3': 'categorical_crossentropy',
            },
            loss_weights={
                'exit1': self.loss_weights[0],
                'exit2': self.loss_weights[1],
                'exit3': self.loss_weights[2],
            },
            metrics={'exit1': 'accuracy', 'exit2': 'accuracy', 'exit3': 'accuracy'}
        )
        
    def fit(self, X_train, y_train_cat, **kwargs):
        return self.model.fit(
            X_train,
            {'exit1': y_train_cat, 'exit2': y_train_cat, 'exit3': y_train_cat},
            **kwargs
        )


def compute_entropy(probs):
    """Compute entropy of probability distribution."""
    return -np.sum(probs * np.log(probs + 1e-10), axis=-1)


def analyze_early_exit_potential(model, X_test, y_test, activity_labels, threshold_range=None):
    """
    Analyze which samples could exit early based on confidence.
    
    Returns analysis of per-class early exit rates and accuracy.
    """
    # Get predictions from all exits
    preds = model.predict(X_test, verbose=0)
    exit1_probs, exit2_probs, exit3_probs = preds
    
    exit1_preds = np.argmax(exit1_probs, axis=1)
    exit2_preds = np.argmax(exit2_probs, axis=1)
    exit3_preds = np.argmax(exit3_probs, axis=1)
    
    exit1_conf = np.max(exit1_probs, axis=1)
    exit2_conf = np.max(exit2_probs, axis=1)
    exit3_conf = np.max(exit3_probs, axis=1)
    
    exit1_entropy = compute_entropy(exit1_probs)
    exit2_entropy = compute_entropy(exit2_probs)
    
    # Per-class analysis
    print("\nPer-Class Analysis:")
    print("-" * 80)
    print(f"{'Activity':<20} {'Exit1 Acc':<12} {'Exit2 Acc':<12} {'Exit3 Acc':<12} {'Exit1 Conf':<12}")
    print("-" * 80)
    
    class_results = {}
    for i, name in activity_labels.items():
        mask = y_test == i
        
        acc1 = accuracy_score(y_test[mask], exit1_preds[mask])
        acc2 = accuracy_score(y_test[mask], exit2_preds[mask])
        acc3 = accuracy_score(y_test[mask], exit3_preds[mask])
        conf1 = np.mean(exit1_conf[mask])
        
        class_results[name] = {
            'exit1_acc': acc1, 'exit2_acc': acc2, 'exit3_acc': acc3,
            'exit1_conf': conf1, 'count': np.sum(mask)
        }
        
        print(f"{name:<20} {acc1*100:>10.1f}% {acc2*100:>10.1f}% {acc3*100:>10.1f}% {conf1:>10.2f}")
    
    # Identify "easy" activities (high accuracy at exit 1)
    easy_activities = [name for name, res in class_results.items() if res['exit1_acc'] > 0.85]
    hard_activities = [name for name, res in class_results.items() if res['exit1_acc'] < 0.70]
    
    print("\n" + "-" * 80)
    print(f"Easy activities (Exit1 >85%): {', '.join(easy_activities) if easy_activities else 'None'}")
    print(f"Hard activities (Exit1 <70%): {', '.join(hard_activities) if hard_activities else 'None'}")
    
    # Threshold analysis
    if threshold_range is None:
        threshold_range = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    
    print("\n\nThreshold Analysis (confidence-based early exit):")
    print("-" * 80)
    print(f"{'Threshold':<12} {'Exit1 %':<12} {'Exit2 %':<12} {'Exit3 %':<12} {'Overall Acc':<12}")
    print("-" * 80)
    
    threshold_results = []
    for thresh in threshold_range:
        # Simulate early exit: exit at first confident prediction
        exit_points = np.zeros(len(X_test), dtype=int)  # 0=exit1, 1=exit2, 2=exit3
        final_preds = np.zeros(len(X_test), dtype=int)
        
        for i in range(len(X_test)):
            if exit1_conf[i] >= thresh:
                exit_points[i] = 0
                final_preds[i] = exit1_preds[i]
            elif exit2_conf[i] >= thresh:
                exit_points[i] = 1
                final_preds[i] = exit2_preds[i]
            else:
                exit_points[i] = 2
                final_preds[i] = exit3_preds[i]
        
        exit1_pct = np.mean(exit_points == 0) * 100
        exit2_pct = np.mean(exit_points == 1) * 100
        exit3_pct = np.mean(exit_points == 2) * 100
        overall_acc = accuracy_score(y_test, final_preds)
        
        threshold_results.append({
            'threshold': thresh,
            'exit1_pct': exit1_pct,
            'exit2_pct': exit2_pct,
            'exit3_pct': exit3_pct,
            'accuracy': overall_acc
        })
        
        print(f"{thresh:<12.2f} {exit1_pct:>10.1f}% {exit2_pct:>10.1f}% {exit3_pct:>10.1f}% {overall_acc*100:>10.2f}%")
    
    return class_results, threshold_results


def run_early_exit_validation(epochs: int = 30, seed: int = 42):
    """Run full early-exit validation."""
    # Set random seeds for reproducibility
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    print("=" * 70)
    print("VALIDATION STEP 3: Early-Exit Feasibility Test")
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
    
    y_train_cat = keras.utils.to_categorical(y_train, data['n_classes'])
    y_test_cat = keras.utils.to_categorical(y_test, data['n_classes'])
    
    input_shape = (data['window_size'], data['n_channels'])
    num_classes = data['n_classes']
    
    # Build and train multi-exit model
    print("\n1. Training Multi-Exit Model (joint training)...")
    model = build_multi_exit_model(input_shape, num_classes)
    trainer = JointExitTrainer(model, loss_weights=[0.3, 0.3, 0.4])
    trainer.compile()
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_exit3_accuracy',
            patience=10,
            restore_best_weights=True,
            mode='max'  # Explicitly set mode for custom metric name
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    history = trainer.fit(
        X_train, y_train_cat,
        validation_split=0.1,
        epochs=epochs,
        batch_size=64,
        callbacks=callbacks,
        verbose=0
    )
    
    # Evaluate all exits
    print("\n2. Evaluating Exit Points...")
    results = model.evaluate(
        X_test,
        {'exit1': y_test_cat, 'exit2': y_test_cat, 'exit3': y_test_cat},
        verbose=0
    )
    
    # Parse results (order: loss, exit1_loss, exit2_loss, exit3_loss, exit1_acc, exit2_acc, exit3_acc)
    exit1_acc = results[4]
    exit2_acc = results[5]
    exit3_acc = results[6]
    
    print(f"\nExit Point Accuracies:")
    print(f"  Exit 1 (after Block 1): {exit1_acc*100:.2f}%")
    print(f"  Exit 2 (after Block 2): {exit2_acc*100:.2f}%")
    print(f"  Exit 3 (final):         {exit3_acc*100:.2f}%")
    
    # Detailed analysis
    print("\n3. Per-Class and Threshold Analysis...")
    class_results, threshold_results = analyze_early_exit_potential(
        model, X_test, y_test, data['activity_labels']
    )
    
    # Compare with single-exit models (independently trained)
    print("\n4. Comparison with Independently Trained Models...")
    single_models = build_single_exit_models(input_shape, num_classes)
    
    single_results = {}
    for name, single_model in single_models.items():
        single_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        single_model.fit(
            X_train, y_train_cat,
            validation_split=0.1,
            epochs=epochs,
            batch_size=64,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
            ],
            verbose=0
        )
        
        _, acc = single_model.evaluate(X_test, y_test_cat, verbose=0)
        single_results[name] = acc
        print(f"  {name}: {acc*100:.2f}%")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VALIDATION VERDICT")
    print("=" * 70)
    
    # Check pass criteria
    exit1_pass = exit1_acc >= 0.70
    exit2_pass = exit2_acc >= 0.85
    
    if exit1_pass and exit2_pass:
        verdict = "PASS"
        detail = "Early exits show sufficient discriminative power"
    elif exit2_pass:
        verdict = "MARGINAL"
        detail = "Exit 2 is viable, but Exit 1 may not provide meaningful savings"
    elif exit1_acc >= 0.60:
        verdict = "MARGINAL"
        detail = "Early exits have limited power - consider different architecture"
    else:
        verdict = "FAIL"
        detail = "Early layers lack discriminative power - single model recommended"
    
    print(f"\n{verdict}: {detail}")
    print(f"\nCriteria Check:")
    print(f"  Exit 1 >= 70%: {'✓' if exit1_pass else '✗'} (actual: {exit1_acc*100:.1f}%)")
    print(f"  Exit 2 >= 85%: {'✓' if exit2_pass else '✗'} (actual: {exit2_acc*100:.1f}%)")
    
    # Estimate potential savings
    if threshold_results:
        # Find threshold that maintains 95% of final accuracy
        target_acc = exit3_acc * 0.98  # 98% of final accuracy
        for tr in threshold_results:
            if tr['accuracy'] >= target_acc:
                early_exit_pct = tr['exit1_pct'] + tr['exit2_pct']
                print(f"\nPotential Savings (at {tr['threshold']} threshold):")
                print(f"  {early_exit_pct:.1f}% of samples exit early")
                print(f"  Accuracy maintained: {tr['accuracy']*100:.1f}% (vs {exit3_acc*100:.1f}%)")
                break
    
    return {
        'exit1_acc': exit1_acc,
        'exit2_acc': exit2_acc,
        'exit3_acc': exit3_acc,
        'class_results': class_results,
        'threshold_results': threshold_results,
        'verdict': verdict
    }


if __name__ == "__main__":
    results = run_early_exit_validation(epochs=30)
