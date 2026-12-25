"""
Training utilities for EfficientHAR-Lite models.

Includes:
- Standard training pipeline
- Multi-exit joint training with weighted losses
- Learning rate schedulers
- Callbacks
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    early_stopping_patience: int = 15
    reduce_lr_patience: int = 7
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6
    use_cosine_schedule: bool = False
    warmup_epochs: int = 5
    
    # Augmentation
    n_augment: int = 2  # number of augmented copies (2 = 3x data)
    mixup_alpha: float = 0.0  # 0.0 = disabled, 0.2 = mild, 0.4 = strong
    
    # Multi-exit specific
    exit_loss_weights: List[float] = None
    
    def __post_init__(self):
        if self.exit_loss_weights is None:
            self.exit_loss_weights = [0.3, 0.3, 0.4]
    
    @classmethod
    def for_config(cls, config_name: str, **overrides) -> 'TrainingConfig':
        """
        Get training config scaled for model tier.
        
        Larger models need: stronger regularization, more augmentation,
        lower LR, more epochs, and label smoothing to combat overfitting 
        from high parameter-to-sample ratios.
        """
        presets = {
            'tiny': {
                'epochs': 50,
                'learning_rate': 0.001,
                'weight_decay': 1e-4,
                'label_smoothing': 0.0,
                'n_augment': 2,
                'mixup_alpha': 0.0,
                'early_stopping_patience': 15,
                'reduce_lr_patience': 7,
                'use_cosine_schedule': False,
            },
            'default': {
                'epochs': 100,
                'learning_rate': 0.001,
                'weight_decay': 5e-4,
                'label_smoothing': 0.1,
                'n_augment': 3,
                'mixup_alpha': 0.2,
                'early_stopping_patience': 20,
                'reduce_lr_patience': 10,
                'use_cosine_schedule': True,
                'warmup_epochs': 5,
            },
            'large': {
                'epochs': 150,
                'learning_rate': 0.0005,
                'weight_decay': 1e-3,
                'label_smoothing': 0.1,
                'n_augment': 5,
                'mixup_alpha': 0.3,
                'early_stopping_patience': 25,
                'reduce_lr_patience': 12,
                'use_cosine_schedule': True,
                'warmup_epochs': 10,
            },
        }
        
        preset = presets.get(config_name.lower(), presets['tiny'])
        preset.update(overrides)
        return cls(**preset)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # For GPU determinism (may slow down training)
    # os.environ['TF_DETERMINISTIC_OPS'] = '1'


def get_callbacks(
    config: TrainingConfig,
    monitor: str = 'val_accuracy',
    mode: str = 'max',
    checkpoint_path: Optional[str] = None
) -> List[callbacks.Callback]:
    """
    Get standard training callbacks.
    
    Args:
        config: Training configuration
        monitor: Metric to monitor
        mode: 'max' or 'min'
        checkpoint_path: Path to save best model
        
    Returns:
        List of Keras callbacks
    """
    callback_list = [
        callbacks.EarlyStopping(
            monitor=monitor,
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            mode=mode,
            verbose=0
        ),
    ]
    
    # Only use ReduceLROnPlateau if not using cosine schedule
    if not config.use_cosine_schedule:
        callback_list.append(
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=config.reduce_lr_factor,
                patience=config.reduce_lr_patience,
                min_lr=config.min_lr,
                verbose=0
            )
        )
    
    if checkpoint_path:
        callback_list.append(
            callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor=monitor,
                save_best_only=True,
                mode=mode,
                verbose=0
            )
        )
    
    return callback_list


# Keras serialization decorator (compatible with Keras 2 and 3)
try:
    _register = keras.saving.register_keras_serializable
except AttributeError:
    _register = keras.utils.register_keras_serializable


@_register(package='EfficientHAR')
class WarmupCosineSchedule(keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup followed by cosine decay.
    
    Registered with Keras serialization so models using this schedule
    can be saved/loaded (required for QAT fine-tuning).
    """
    def __init__(self, peak_lr, warmup_steps, decay_steps, min_lr=1e-6):
        super().__init__()
        self.peak_lr = float(peak_lr)
        self.warmup_steps = int(warmup_steps)
        self.decay_steps = int(decay_steps)
        self.min_lr = float(min_lr)
    
    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_steps = tf.cast(self.warmup_steps, tf.float32)
        
        # Linear warmup
        warmup_lr = self.peak_lr * (step / tf.maximum(warmup_steps, 1.0))
        
        # Cosine decay
        decay_step = step - warmup_steps
        decay_steps = tf.cast(self.decay_steps, tf.float32)
        cosine_frac = tf.minimum(decay_step / tf.maximum(decay_steps, 1.0), 1.0)
        cosine_lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1.0 + tf.cos(np.pi * cosine_frac))
        
        return tf.cond(step < warmup_steps, lambda: warmup_lr, lambda: cosine_lr)
    
    def get_config(self):
        return {
            'peak_lr': self.peak_lr,
            'warmup_steps': self.warmup_steps,
            'decay_steps': self.decay_steps,
            'min_lr': self.min_lr,
        }


def get_lr_schedule(config: TrainingConfig, steps_per_epoch: int):
    """
    Get learning rate schedule.
    
    Returns CosineDecay with linear warmup if enabled, else None 
    (ReduceLROnPlateau callback handles scheduling).
    """
    if not config.use_cosine_schedule:
        return config.learning_rate
    
    total_steps = config.epochs * steps_per_epoch
    warmup_steps = min(config.warmup_epochs * steps_per_epoch, 
                       total_steps // 4)  # cap warmup at 25% of total
    
    # Cosine decay after warmup
    decay_steps = max(1, total_steps - warmup_steps)
    
    if warmup_steps > 0:
        return WarmupCosineSchedule(
            peak_lr=config.learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            min_lr=config.min_lr,
        )
    
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=config.learning_rate,
        decay_steps=decay_steps,
        alpha=config.min_lr / config.learning_rate,
    )


def _make_optimizer(config: TrainingConfig, steps_per_epoch: int = None):
    """Create AdamW optimizer with optional cosine schedule."""
    lr = config.learning_rate
    if config.use_cosine_schedule and steps_per_epoch:
        lr = get_lr_schedule(config, steps_per_epoch)
    
    return keras.optimizers.AdamW(
        learning_rate=lr,
        weight_decay=config.weight_decay,
    )


def _get_loss(config: TrainingConfig):
    """Get loss function with optional label smoothing."""
    if config.label_smoothing > 0:
        return keras.losses.CategoricalCrossentropy(
            label_smoothing=config.label_smoothing
        )
    return 'categorical_crossentropy'


def compile_single_exit_model(
    model: keras.Model,
    config: TrainingConfig,
    steps_per_epoch: int = None
) -> keras.Model:
    """Compile a single-exit model with AdamW and optional label smoothing."""
    optimizer = _make_optimizer(config, steps_per_epoch)
    
    model.compile(
        optimizer=optimizer,
        loss=_get_loss(config),
        metrics=['accuracy']
    )
    
    return model


def compile_multi_exit_model(
    model: keras.Model,
    config: TrainingConfig,
    steps_per_epoch: int = None
) -> keras.Model:
    """
    Compile a multi-exit model with weighted losses.
    
    Loss weights determine the contribution of each exit to total loss.
    Default: [0.3, 0.3, 0.4] - final exit gets slightly more weight.
    """
    optimizer = _make_optimizer(config, steps_per_epoch)
    loss_fn = _get_loss(config)
    
    model.compile(
        optimizer=optimizer,
        loss={
            'exit1': loss_fn,
            'exit2': loss_fn,
            'exit3': loss_fn,
        },
        loss_weights={
            'exit1': config.exit_loss_weights[0],
            'exit2': config.exit_loss_weights[1],
            'exit3': config.exit_loss_weights[2],
        },
        metrics={
            'exit1': 'accuracy',
            'exit2': 'accuracy',
            'exit3': 'accuracy',
        }
    )
    
    return model


class MultiExitTrainer:
    """
    Trainer for multi-exit models.
    
    Handles joint training with weighted losses and proper callback setup.
    """
    
    def __init__(
        self,
        model: keras.Model,
        config: TrainingConfig = None
    ):
        self.model = model
        self.config = config or TrainingConfig()
        self.history = None
        
    def compile(self, steps_per_epoch: int = None):
        """Compile the multi-exit model."""
        compile_multi_exit_model(self.model, self.config, steps_per_epoch)
        return self
        
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        validation_split: float = 0.1,
        verbose: int = 0
    ) -> Dict[str, Any]:
        """
        Train the multi-exit model.
        
        Args:
            X_train: Training data
            y_train: Training labels (one-hot encoded)
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            validation_split: Validation split if X_val not provided
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        # Prepare labels for all exits
        y_train_dict = {
            'exit1': y_train,
            'exit2': y_train,
            'exit3': y_train,
        }
        
        # Callbacks for multi-exit model
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_exit3_accuracy',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                mode='max',
                verbose=0
            ),
        ]
        
        # Only use ReduceLROnPlateau if not using cosine schedule
        if not self.config.use_cosine_schedule:
            callback_list.append(
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=self.config.reduce_lr_factor,
                    patience=self.config.reduce_lr_patience,
                    min_lr=self.config.min_lr,
                    verbose=0
                )
            )
        
        if X_val is not None and y_val is not None:
            validation_data = (
                X_val,
                {'exit1': y_val, 'exit2': y_val, 'exit3': y_val}
            )
            val_split = None
        else:
            validation_data = None
            val_split = validation_split
        
        self.history = self.model.fit(
            X_train,
            y_train_dict,
            validation_data=validation_data,
            validation_split=val_split,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        return self.history.history
    
    def fit_dataset(
        self,
        train_dataset,
        validation_data: Tuple,
        steps_per_epoch: int,
        verbose: int = 0
    ) -> Dict[str, Any]:
        """
        Train multi-exit model from a tf.data.Dataset (e.g., with mixup).
        """
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_exit3_accuracy',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                mode='max',
                verbose=0
            ),
        ]
        
        if not self.config.use_cosine_schedule:
            callback_list.append(
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=self.config.reduce_lr_factor,
                    patience=self.config.reduce_lr_patience,
                    min_lr=self.config.min_lr,
                    verbose=0
                )
            )
        
        self.history = self.model.fit(
            train_dataset,
            validation_data=validation_data,
            epochs=self.config.epochs,
            steps_per_epoch=steps_per_epoch,
            callbacks=callback_list,
            verbose=verbose
        )
        
        return self.history.history
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Returns:
            Dictionary with metrics for each exit
        """
        y_test_dict = {
            'exit1': y_test,
            'exit2': y_test,
            'exit3': y_test,
        }
        
        results = self.model.evaluate(X_test, y_test_dict, verbose=0)
        
        # Parse results - order: loss, exit1_loss, exit2_loss, exit3_loss, 
        #                        exit1_acc, exit2_acc, exit3_acc
        return {
            'total_loss': results[0],
            'exit1_loss': results[1],
            'exit2_loss': results[2],
            'exit3_loss': results[3],
            'exit1_accuracy': results[4],
            'exit2_accuracy': results[5],
            'exit3_accuracy': results[6],
        }


class AdaptiveInference:
    """
    Adaptive inference with early-exit support.
    
    Uses confidence threshold to determine when to exit early.
    """
    
    def __init__(
        self,
        model: keras.Model,
        confidence_threshold: float = 0.8
    ):
        self.model = model
        self.confidence_threshold = confidence_threshold
        
    def predict_single(self, x: np.ndarray) -> Tuple[int, int, float]:
        """
        Predict with early-exit for a single sample.
        
        Args:
            x: Single input sample (window_size, channels)
            
        Returns:
            Tuple of (predicted_class, exit_point, confidence)
        """
        # Add batch dimension
        x_batch = np.expand_dims(x, axis=0)
        
        # Get predictions from all exits
        exit1_probs, exit2_probs, exit3_probs = self.model.predict(
            x_batch, verbose=0
        )
        
        # Check Exit 1
        exit1_conf = np.max(exit1_probs)
        if exit1_conf >= self.confidence_threshold:
            return np.argmax(exit1_probs), 1, exit1_conf
        
        # Check Exit 2
        exit2_conf = np.max(exit2_probs)
        if exit2_conf >= self.confidence_threshold:
            return np.argmax(exit2_probs), 2, exit2_conf
        
        # Use Exit 3 (final)
        exit3_conf = np.max(exit3_probs)
        return np.argmax(exit3_probs), 3, exit3_conf
    
    def predict_batch(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with early-exit for a batch.
        
        Args:
            X: Batch of inputs (batch_size, window_size, channels)
            
        Returns:
            Tuple of (predictions, exit_points, confidences)
        """
        predictions = np.zeros(len(X), dtype=np.int32)
        exit_points = np.zeros(len(X), dtype=np.int32)
        confidences = np.zeros(len(X), dtype=np.float32)
        
        # Get all exit predictions at once
        exit1_probs, exit2_probs, exit3_probs = self.model.predict(X, verbose=0)
        
        exit1_conf = np.max(exit1_probs, axis=1)
        exit2_conf = np.max(exit2_probs, axis=1)
        exit3_conf = np.max(exit3_probs, axis=1)
        
        exit1_pred = np.argmax(exit1_probs, axis=1)
        exit2_pred = np.argmax(exit2_probs, axis=1)
        exit3_pred = np.argmax(exit3_probs, axis=1)
        
        for i in range(len(X)):
            if exit1_conf[i] >= self.confidence_threshold:
                predictions[i] = exit1_pred[i]
                exit_points[i] = 1
                confidences[i] = exit1_conf[i]
            elif exit2_conf[i] >= self.confidence_threshold:
                predictions[i] = exit2_pred[i]
                exit_points[i] = 2
                confidences[i] = exit2_conf[i]
            else:
                predictions[i] = exit3_pred[i]
                exit_points[i] = 3
                confidences[i] = exit3_conf[i]
        
        return predictions, exit_points, confidences
    
    def compute_exit_statistics(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute early-exit statistics on a dataset.
        
        Returns:
            Dictionary with exit distribution and accuracy
        """
        predictions, exit_points, confidences = self.predict_batch(X)
        
        accuracy = np.mean(predictions == y)
        
        exit_dist = {
            'exit1_pct': np.mean(exit_points == 1) * 100,
            'exit2_pct': np.mean(exit_points == 2) * 100,
            'exit3_pct': np.mean(exit_points == 3) * 100,
        }
        
        # Per-exit accuracy
        exit_acc = {}
        for exit_num in [1, 2, 3]:
            mask = exit_points == exit_num
            if np.sum(mask) > 0:
                exit_acc[f'exit{exit_num}_acc'] = np.mean(
                    predictions[mask] == y[mask]
                ) * 100
            else:
                exit_acc[f'exit{exit_num}_acc'] = 0.0
        
        return {
            'overall_accuracy': accuracy * 100,
            'threshold': self.confidence_threshold,
            **exit_dist,
            **exit_acc,
            'avg_confidence': np.mean(confidences),
        }


def train_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: TrainingConfig = None,
    multi_exit: bool = False,
    seed: int = 42
) -> Tuple[keras.Model, Dict[str, Any]]:
    """
    High-level training function.
    
    Args:
        model: Keras model to train
        X_train: Training data
        y_train: Training labels (integer class indices)
        X_test: Test data
        y_test: Test labels (integer class indices)
        config: Training configuration
        multi_exit: Whether this is a multi-exit model
        seed: Random seed
        
    Returns:
        Tuple of (trained_model, results_dict)
    """
    set_seed(seed)
    config = config or TrainingConfig()
    
    # Get number of classes
    num_classes = len(np.unique(y_train))
    
    # One-hot encode labels
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    # Manual validation split (needed for mixup tf.data pipeline)
    n_val = max(1, int(len(X_train) * 0.1))
    indices = np.random.permutation(len(X_train))
    val_idx, train_idx = indices[:n_val], indices[n_val:]
    
    X_val, y_val_cat = X_train[val_idx], y_train_cat[val_idx]
    X_tr, y_tr_cat = X_train[train_idx], y_train_cat[train_idx]
    
    # Compute steps per epoch for cosine schedule
    steps_per_epoch = max(1, len(X_tr) // config.batch_size)
    
    # Build mixup dataset if enabled
    use_mixup = config.mixup_alpha > 0
    train_dataset = None
    
    if use_mixup:
        from src.data.augmentation import create_mixup_dataset
        
        if multi_exit:
            y_dict = {'exit1': y_tr_cat, 'exit2': y_tr_cat, 'exit3': y_tr_cat}
        else:
            y_dict = y_tr_cat
        
        train_dataset = create_mixup_dataset(
            X_tr, y_dict,
            batch_size=config.batch_size,
            alpha=config.mixup_alpha,
            seed=seed
        )
    
    if multi_exit:
        trainer = MultiExitTrainer(model, config)
        trainer.compile(steps_per_epoch=steps_per_epoch)
        
        if use_mixup:
            val_data = (X_val, {'exit1': y_val_cat, 'exit2': y_val_cat, 'exit3': y_val_cat})
            history = trainer.fit_dataset(train_dataset, val_data,
                                          steps_per_epoch=steps_per_epoch, verbose=0)
        else:
            history = trainer.fit(X_tr, y_tr_cat, X_val, y_val_cat, verbose=0)
        
        eval_results = trainer.evaluate(X_test, y_test_cat)
        
        results = {
            'history': history,
            **eval_results,
        }
    else:
        compile_single_exit_model(model, config, steps_per_epoch=steps_per_epoch)
        
        callback_list = get_callbacks(config)
        
        if use_mixup:
            history = model.fit(
                train_dataset,
                validation_data=(X_val, y_val_cat),
                epochs=config.epochs,
                steps_per_epoch=steps_per_epoch,
                callbacks=callback_list,
                verbose=0
            )
        else:
            history = model.fit(
                X_tr, y_tr_cat,
                validation_data=(X_val, y_val_cat),
                epochs=config.epochs,
                batch_size=config.batch_size,
                callbacks=callback_list,
                verbose=0
            )
        
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        
        results = {
            'history': history.history,
            'test_loss': test_loss,
            'test_accuracy': test_acc,
        }
    
    return model, results
