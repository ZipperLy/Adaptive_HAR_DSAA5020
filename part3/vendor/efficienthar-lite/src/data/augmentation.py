"""
Data Augmentation for Time-Series HAR Data

Implements various augmentation techniques specifically designed for
IMU-based Human Activity Recognition:
- Jittering (adding noise)
- Scaling (magnitude variation)
- Rotation (simulating sensor orientation changes)
- Time Warping (temporal distortion)
- Permutation (segment shuffling)
- Magnitude Warping
- Window Slicing

Expected improvement: +2-3% accuracy based on literature.
"""

import numpy as np
from typing import Tuple, List, Optional, Callable
from scipy.interpolate import CubicSpline


def jitter(x: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """
    Add random Gaussian noise to the signal.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        sigma: Standard deviation of noise (relative to signal std)
        
    Returns:
        Augmented signal
    """
    noise = np.random.normal(0, sigma, x.shape)
    return x + noise


def scaling(x: np.ndarray, sigma: float = 0.1) -> np.ndarray:
    """
    Scale the signal magnitude by a random factor.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        sigma: Standard deviation of scaling factor
        
    Returns:
        Augmented signal
    """
    # Generate one scaling factor per sample
    factor = np.random.normal(1.0, sigma, (x.shape[0], 1, 1))
    return x * factor


def rotation(x: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """
    Apply random rotation to simulate sensor orientation changes.
    
    For 6-channel data (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z),
    applies the same rotation to both accelerometer and gyroscope.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        max_angle: Maximum rotation angle in degrees
        
    Returns:
        Augmented signal
    """
    n_samples = x.shape[0]
    n_channels = x.shape[2]
    
    # Only apply rotation to 3D vectors (acc and gyro)
    if n_channels < 3:
        return x
    
    x_aug = x.copy()
    
    for i in range(n_samples):
        # Random rotation angles
        angles = np.random.uniform(-max_angle, max_angle, 3) * np.pi / 180
        
        # Rotation matrices for each axis
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(angles[0]), -np.sin(angles[0])],
            [0, np.sin(angles[0]), np.cos(angles[0])]
        ])
        Ry = np.array([
            [np.cos(angles[1]), 0, np.sin(angles[1])],
            [0, 1, 0],
            [-np.sin(angles[1]), 0, np.cos(angles[1])]
        ])
        Rz = np.array([
            [np.cos(angles[2]), -np.sin(angles[2]), 0],
            [np.sin(angles[2]), np.cos(angles[2]), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        
        # Apply rotation to accelerometer (first 3 channels)
        x_aug[i, :, :3] = x[i, :, :3] @ R.T
        
        # Apply rotation to gyroscope (channels 3-6) if present
        if n_channels >= 6:
            x_aug[i, :, 3:6] = x[i, :, 3:6] @ R.T
    
    return x_aug


def time_warp(x: np.ndarray, sigma: float = 0.2, n_knots: int = 4) -> np.ndarray:
    """
    Apply smooth temporal distortion using cubic splines.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        sigma: Standard deviation of warping
        n_knots: Number of knots for the spline
        
    Returns:
        Augmented signal
    """
    n_samples, n_steps, n_channels = x.shape
    x_aug = np.zeros_like(x)
    
    # Original time stamps
    orig_steps = np.arange(n_steps)
    
    for i in range(n_samples):
        # Generate random warp path
        warp_steps = np.linspace(0, n_steps - 1, n_knots + 2)
        warp_values = np.random.normal(loc=warp_steps, scale=sigma * n_steps / n_knots)
        warp_values[0] = 0
        warp_values[-1] = n_steps - 1
        warp_values = np.sort(warp_values)
        
        # Create warping function
        warper = CubicSpline(warp_steps, warp_values)
        warped_steps = warper(orig_steps)
        warped_steps = np.clip(warped_steps, 0, n_steps - 1)
        
        # Apply warping to each channel
        for c in range(n_channels):
            x_aug[i, :, c] = np.interp(orig_steps, warped_steps, x[i, :, c])
    
    return x_aug


def magnitude_warp(x: np.ndarray, sigma: float = 0.2, n_knots: int = 4) -> np.ndarray:
    """
    Apply smooth magnitude variation using cubic splines.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        sigma: Standard deviation of magnitude warping
        n_knots: Number of knots for the spline
        
    Returns:
        Augmented signal
    """
    n_samples, n_steps, n_channels = x.shape
    
    # Original time stamps
    orig_steps = np.arange(n_steps)
    warp_steps = np.linspace(0, n_steps - 1, n_knots + 2)
    
    x_aug = np.zeros_like(x)
    
    for i in range(n_samples):
        # Generate random magnitude curve
        warp_values = np.random.normal(loc=1.0, scale=sigma, size=n_knots + 2)
        warper = CubicSpline(warp_steps, warp_values)
        mag_warp = warper(orig_steps)
        
        # Apply to all channels
        x_aug[i] = x[i] * mag_warp[:, np.newaxis]
    
    return x_aug


def permutation(x: np.ndarray, n_segments: int = 4) -> np.ndarray:
    """
    Randomly permute segments of the signal.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        n_segments: Number of segments to permute
        
    Returns:
        Augmented signal
    """
    n_samples, n_steps, n_channels = x.shape
    segment_len = n_steps // n_segments
    
    x_aug = np.zeros_like(x)
    
    for i in range(n_samples):
        # Split into segments
        segments = []
        for j in range(n_segments):
            start = j * segment_len
            end = start + segment_len if j < n_segments - 1 else n_steps
            segments.append(x[i, start:end, :])
        
        # Shuffle segments
        np.random.shuffle(segments)
        
        # Concatenate
        x_aug[i] = np.concatenate(segments, axis=0)[:n_steps]
    
    return x_aug


def window_slice(x: np.ndarray, reduce_ratio: float = 0.9) -> np.ndarray:
    """
    Extract a random slice of the window and resize to original length.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        reduce_ratio: Ratio of original length to keep
        
    Returns:
        Augmented signal
    """
    n_samples, n_steps, n_channels = x.shape
    target_len = max(1, int(n_steps * reduce_ratio))
    
    x_aug = np.zeros_like(x)
    
    for i in range(n_samples):
        # Random start position
        start = np.random.randint(0, n_steps - target_len + 1)
        end = start + target_len
        
        # Extract slice
        slice_data = x[i, start:end, :]
        
        # Resize to original length using linear interpolation
        for c in range(n_channels):
            x_aug[i, :, c] = np.interp(
                np.linspace(0, target_len - 1, n_steps),
                np.arange(target_len),
                slice_data[:, c]
            )
    
    return x_aug


def channel_dropout(x: np.ndarray, p: float = 0.1) -> np.ndarray:
    """
    Randomly zero out entire channels.
    
    Args:
        x: Input signal (samples, time_steps, channels)
        p: Probability of dropping each channel
        
    Returns:
        Augmented signal
    """
    n_samples, n_steps, n_channels = x.shape
    x_aug = x.copy()
    
    for i in range(n_samples):
        # Randomly select channels to drop
        mask = np.random.random(n_channels) > p
        x_aug[i] = x[i] * mask[np.newaxis, :]
    
    return x_aug


class HARDataAugmentor:
    """
    Configurable data augmentation pipeline for HAR.
    
    Example:
        augmentor = HARDataAugmentor(
            jitter_sigma=0.05,
            scaling_sigma=0.1,
            rotation_angle=15,
            use_time_warp=True
        )
        X_aug, y_aug = augmentor.augment(X_train, y_train, n_augment=2)
    """
    
    def __init__(
        self,
        jitter_sigma: float = 0.05,
        scaling_sigma: float = 0.1,
        rotation_angle: float = 15.0,
        time_warp_sigma: float = 0.2,
        mag_warp_sigma: float = 0.2,
        permutation_segments: int = 4,
        window_slice_ratio: float = 0.9,
        channel_dropout_p: float = 0.1,
        use_jitter: bool = True,
        use_scaling: bool = True,
        use_rotation: bool = True,
        use_time_warp: bool = True,
        use_mag_warp: bool = True,
        use_permutation: bool = False,  # Can hurt accuracy for HAR
        use_window_slice: bool = False,
        use_channel_dropout: bool = False,
    ):
        self.transforms = []
        
        if use_jitter:
            self.transforms.append(('jitter', lambda x: jitter(x, jitter_sigma)))
        if use_scaling:
            self.transforms.append(('scaling', lambda x: scaling(x, scaling_sigma)))
        if use_rotation:
            self.transforms.append(('rotation', lambda x: rotation(x, rotation_angle)))
        if use_time_warp:
            self.transforms.append(('time_warp', lambda x: time_warp(x, time_warp_sigma)))
        if use_mag_warp:
            self.transforms.append(('mag_warp', lambda x: magnitude_warp(x, mag_warp_sigma)))
        if use_permutation:
            self.transforms.append(('permutation', lambda x: permutation(x, permutation_segments)))
        if use_window_slice:
            self.transforms.append(('window_slice', lambda x: window_slice(x, window_slice_ratio)))
        if use_channel_dropout:
            self.transforms.append(('channel_dropout', lambda x: channel_dropout(x, channel_dropout_p)))
    
    def apply_random_transform(self, x: np.ndarray) -> np.ndarray:
        """Apply a single random transform."""
        if not self.transforms:
            return x
        name, transform = self.transforms[np.random.randint(len(self.transforms))]
        return transform(x)
    
    def apply_all_transforms(self, x: np.ndarray) -> np.ndarray:
        """Apply all transforms sequentially with random order."""
        indices = np.random.permutation(len(self.transforms))
        for idx in indices:
            name, transform = self.transforms[idx]
            # Apply each transform with 50% probability
            if np.random.random() > 0.5:
                x = transform(x)
        return x
    
    def augment(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_augment: int = 1,
        mode: str = 'random'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment the dataset.
        
        Args:
            X: Input data (samples, time_steps, channels)
            y: Labels
            n_augment: Number of augmented copies per sample
            mode: 'random' (single transform) or 'all' (all transforms)
            
        Returns:
            Tuple of (augmented_X, augmented_y) including originals
        """
        X_aug_list = [X]
        y_aug_list = [y]
        
        for _ in range(n_augment):
            if mode == 'random':
                X_aug = self.apply_random_transform(X.copy())
            else:
                X_aug = self.apply_all_transforms(X.copy())
            X_aug_list.append(X_aug)
            y_aug_list.append(y.copy())
        
        return np.concatenate(X_aug_list), np.concatenate(y_aug_list)


def create_augmented_dataset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_augment: int = 2,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create an augmented training dataset with default settings.
    
    Recommended settings based on HAR literature:
    - Jittering: Always helpful
    - Scaling: Usually helpful
    - Rotation: Important for real-world robustness
    - Time/Magnitude Warp: Moderate improvement
    
    Args:
        X_train: Training data (samples, time_steps, channels)
        y_train: Training labels
        n_augment: Number of augmented copies (2 = 3x original size)
        seed: Random seed
        
    Returns:
        Augmented (X, y)
    """
    np.random.seed(seed)
    
    augmentor = HARDataAugmentor(
        jitter_sigma=0.05,
        scaling_sigma=0.1,
        rotation_angle=15.0,
        time_warp_sigma=0.2,
        mag_warp_sigma=0.2,
        use_jitter=True,
        use_scaling=True,
        use_rotation=True,
        use_time_warp=True,
        use_mag_warp=True,
        use_permutation=False,  # Can hurt temporal patterns
        use_window_slice=False,
        use_channel_dropout=False,
    )
    
    X_aug, y_aug = augmentor.augment(X_train, y_train, n_augment=n_augment, mode='all')
    
    # Shuffle
    indices = np.random.permutation(len(X_aug))
    
    print(f"Augmented dataset: {len(X_train)} -> {len(X_aug)} samples ({len(X_aug)/len(X_train):.1f}x)")
    
    return X_aug[indices], y_aug[indices]


if __name__ == '__main__':
    # Quick test
    np.random.seed(42)
    
    # Simulated data
    X = np.random.randn(100, 128, 6).astype(np.float32)
    y = np.random.randint(0, 6, 100)
    
    print("Testing augmentation functions...")
    
    # Test each augmentation
    print(f"Original shape: {X.shape}")
    print(f"Jitter: {jitter(X).shape}")
    print(f"Scaling: {scaling(X).shape}")
    print(f"Rotation: {rotation(X).shape}")
    print(f"Time Warp: {time_warp(X).shape}")
    print(f"Magnitude Warp: {magnitude_warp(X).shape}")
    print(f"Permutation: {permutation(X).shape}")
    print(f"Window Slice: {window_slice(X).shape}")
    
    # Test full augmentation pipeline
    X_aug, y_aug = create_augmented_dataset(X, y, n_augment=2, seed=42)
    print(f"\nFull pipeline: {X.shape} -> {X_aug.shape}")
    print(f"Labels: {y.shape} -> {y_aug.shape}")
    
    print("\nAugmentation test passed!")


def create_mixup_dataset(X, y_dict, batch_size, alpha=0.2, seed=42):
    """
    Create a tf.data.Dataset with on-the-fly mixup augmentation.
    
    Mixup interpolates between random pairs of training samples:
        x_mix = lambda * x_i + (1 - lambda) * x_j
        y_mix = lambda * y_i + (1 - lambda) * y_j
    
    where lambda ~ Beta(alpha, alpha), always in [0, 1].
    
    Args:
        X: Training data array
        y_dict: Labels dict (for multi-exit: {'exit1': y, 'exit2': y, 'exit3': y})
                or array (for single-exit)
        batch_size: Batch size
        alpha: Beta distribution parameter (0.2 = mild, 0.4 = strong)
        seed: Random seed
        
    Returns:
        tf.data.Dataset yielding mixup-augmented batches (infinite, repeating)
    """
    import tensorflow as tf
    
    is_multi_exit = isinstance(y_dict, dict)
    
    if is_multi_exit:
        y = y_dict['exit1']  # all exits have same labels
    else:
        y = y_dict
    
    n_samples = len(X)
    tf_alpha = tf.constant(alpha, dtype=tf.float32)
    
    def mixup_batch(x_batch, y_batch):
        bs = tf.shape(x_batch)[0]
        
        # Sample lambda from Beta(alpha, alpha) using two Gamma samples
        # Beta(a, b) = Gamma(a,1) / (Gamma(a,1) + Gamma(b,1))
        g1 = tf.random.gamma([bs, 1, 1], tf_alpha)
        g2 = tf.random.gamma([bs, 1, 1], tf_alpha)
        lam = g1 / (g1 + g2 + 1e-8)  # in [0, 1]
        lam = tf.maximum(lam, 1.0 - lam)  # ensure >= 0.5 (closer to original)
        
        # Shuffle indices for mixing partner
        indices = tf.random.shuffle(tf.range(bs))
        
        # Mix inputs
        x_mixed = lam * x_batch + (1.0 - lam) * tf.gather(x_batch, indices)
        
        # Mix labels (reshape lambda for label dims)
        lam_y = lam[:, 0, 0:1]  # (batch, 1)
        y_mixed = lam_y * y_batch + (1.0 - lam_y) * tf.gather(y_batch, indices)
        
        return x_mixed, y_mixed
    
    # Create base dataset with repeat for multi-epoch training
    dataset = tf.data.Dataset.from_tensor_slices((X.astype('float32'), y.astype('float32')))
    dataset = dataset.shuffle(n_samples, seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.repeat()  # infinite so model.fit with steps_per_epoch works
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.map(mixup_batch, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_multi_exit:
        # Replicate labels for all exits
        dataset = dataset.map(
            lambda x, y_m: (x, {'exit1': y_m, 'exit2': y_m, 'exit3': y_m}),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
