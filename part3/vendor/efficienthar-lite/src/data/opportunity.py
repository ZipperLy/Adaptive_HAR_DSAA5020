"""
OPPORTUNITY Dataset Loader

The OPPORTUNITY dataset is a large-scale dataset for human activity recognition
with rich sensor data collected from 4 subjects performing daily activities.

Sensors: 72 sensors including body-worn IMUs, object sensors, and ambient sensors
Activities: Locomotion modes and gestures

Sampling rate: 30 Hz
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List, Optional


# Locomotion labels (column 244)
LOCOMOTION_LABELS = {
    0: 'Null',
    1: 'Stand',
    2: 'Walk',
    4: 'Sit',
    5: 'Lie'
}

# Mid-level gesture labels (column 250) - commonly used for benchmarking
GESTURE_LABELS = {
    0: 'Null',
    406516: 'Open Door 1',
    406517: 'Open Door 2', 
    404516: 'Close Door 1',
    404517: 'Close Door 2',
    406520: 'Open Fridge',
    404520: 'Close Fridge',
    406505: 'Open Dishwasher',
    404505: 'Close Dishwasher',
    406519: 'Open Drawer 1',
    404519: 'Close Drawer 1',
    406511: 'Open Drawer 2',
    404511: 'Close Drawer 2',
    406508: 'Open Drawer 3',
    404508: 'Close Drawer 3',
    408512: 'Clean Table',
    407521: 'Drink from Cup',
    405506: 'Toggle Switch'
}

# Body-worn sensor columns (most commonly used)
# Back sensor: columns 1-13
# RUA (Right Upper Arm): columns 14-26
# RLA (Right Lower Arm): columns 27-45 
# LUA (Left Upper Arm): columns 46-58
# LLA (Left Lower Arm): columns 59-77
# Body sensors provide: acc(3), gyro(3), magnetic(3), quaternion(4)

# Simplified: just accelerometers from body
BACK_ACC = [1, 2, 3]
RUA_ACC = [14, 15, 16]
RLA_ACC = [27, 28, 29]
LUA_ACC = [46, 47, 48]
LLA_ACC = [59, 60, 61]

# Accelerometer + Gyroscope
BACK_ACC_GYRO = [1, 2, 3, 4, 5, 6]
RUA_ACC_GYRO = [14, 15, 16, 17, 18, 19]
RLA_ACC_GYRO = [27, 28, 29, 30, 31, 32]


def load_opportunity_file(filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a single OPPORTUNITY data file.
    
    Returns:
        X: sensor data
        y_locomotion: locomotion labels
        y_gesture: gesture labels
    """
    data = np.loadtxt(filepath, delimiter=' ')
    
    # Sensor columns (excluding timestamps and labels)
    X = data[:, 1:243]  # Main sensor data
    
    # Labels
    y_locomotion = data[:, 243].astype(int)  # Column 244 (0-indexed: 243)
    y_gesture = data[:, 249].astype(int)      # Column 250 (0-indexed: 249)
    
    return X, y_locomotion, y_gesture


def interpolate_nan(data: np.ndarray) -> np.ndarray:
    """Interpolate NaN values in sensor data."""
    result = data.copy()
    for col in range(data.shape[1]):
        col_data = result[:, col]
        nan_mask = np.isnan(col_data)
        if nan_mask.any():
            valid_indices = np.where(~nan_mask)[0]
            if len(valid_indices) > 0:
                result[nan_mask, col] = np.interp(
                    np.where(nan_mask)[0],
                    valid_indices,
                    col_data[valid_indices]
                )
            else:
                result[:, col] = 0
    return result


def segment_data(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int = 64,  # ~2s at 30Hz
    step_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment continuous data into windows."""
    windows_X = []
    windows_y = []
    
    for start in range(0, len(X) - window_size + 1, step_size):
        end = start + window_size
        window_X = X[start:end]
        window_y = y[start:end]
        
        # Use majority label, skip Null (0)
        labels, counts = np.unique(window_y, return_counts=True)
        majority_label = labels[np.argmax(counts)]
        
        if majority_label != 0 and counts[np.argmax(counts)] > window_size * 0.5:
            windows_X.append(window_X)
            windows_y.append(majority_label)
    
    if len(windows_X) == 0:
        return np.array([]), np.array([])
    
    return np.array(windows_X), np.array(windows_y)


def load_opportunity(
    data_dir: str = "datasets",
    window_size: int = 64,
    step_size: int = 32,
    test_subject: int = 4,
    task: str = 'locomotion',
    sensor_config: str = 'acc_gyro'
) -> Dict:
    """
    Load OPPORTUNITY dataset.
    
    Args:
        data_dir: Directory containing the dataset
        window_size: Window size for segmentation
        step_size: Step size for sliding window
        test_subject: Subject ID for testing (1-4), rest for training
        task: 'locomotion' or 'gesture'
        sensor_config: Which sensors to use:
            - 'acc': Accelerometers only (15 channels from 5 body locations)
            - 'acc_gyro': Accelerometers + Gyroscopes (30 channels)
            - 'full_body': All body sensors (77 channels)
            - 'all': All sensors (242 channels)
            
    Returns:
        Dictionary with X_train, y_train, X_test, y_test, etc.
    """
    dataset_path = Path(data_dir) / "OpportunityUCIDataset" / "dataset"
    
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"OPPORTUNITY dataset not found at {dataset_path}. "
            "Please download from: https://archive.ics.uci.edu/ml/datasets/OPPORTUNITY+Activity+Recognition"
        )
    
    print(f"Loading OPPORTUNITY dataset (task: {task})...")
    
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    # Load all subjects
    for subject_id in range(1, 5):
        # ADL files (Activities of Daily Living)
        for adl_id in range(1, 6):
            filepath = dataset_path / f"S{subject_id}-ADL{adl_id}.dat"
            if not filepath.exists():
                continue
            
            X_raw, y_loco, y_gesture = load_opportunity_file(str(filepath))
            X_raw = interpolate_nan(X_raw)
            
            y_raw = y_loco if task == 'locomotion' else y_gesture
            
            X_windows, y_windows = segment_data(X_raw, y_raw, window_size, step_size)
            
            if len(X_windows) == 0:
                continue
            
            if subject_id == test_subject:
                all_X_test.append(X_windows)
                all_y_test.append(y_windows)
            else:
                all_X_train.append(X_windows)
                all_y_train.append(y_windows)
        
        # Also load Drill session
        drill_path = dataset_path / f"S{subject_id}-Drill.dat"
        if drill_path.exists():
            X_raw, y_loco, y_gesture = load_opportunity_file(str(drill_path))
            X_raw = interpolate_nan(X_raw)
            y_raw = y_loco if task == 'locomotion' else y_gesture
            
            X_windows, y_windows = segment_data(X_raw, y_raw, window_size, step_size)
            
            if len(X_windows) > 0:
                if subject_id == test_subject:
                    all_X_test.append(X_windows)
                    all_y_test.append(y_windows)
                else:
                    all_X_train.append(X_windows)
                    all_y_train.append(y_windows)
    
    if not all_X_train or not all_X_test:
        raise ValueError("No data loaded. Check dataset path.")
    
    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    X_test = np.concatenate(all_X_test, axis=0)
    y_test = np.concatenate(all_y_test, axis=0)
    
    # Select channels based on sensor config
    if sensor_config == 'acc':
        channels = BACK_ACC + RUA_ACC + RLA_ACC + LUA_ACC + LLA_ACC
    elif sensor_config == 'acc_gyro':
        channels = BACK_ACC_GYRO + RUA_ACC_GYRO + RLA_ACC_GYRO
        # Add remaining arms
        channels += [46, 47, 48, 49, 50, 51]  # LUA
        channels += [59, 60, 61, 62, 63, 64]  # LLA
    elif sensor_config == 'full_body':
        channels = list(range(77))  # First 77 columns are body sensors
    else:  # 'all'
        channels = list(range(242))
    
    X_train = X_train[:, :, channels]
    X_test = X_test[:, :, channels]
    
    # Remap labels
    unique_labels = sorted(set(np.concatenate([y_train, y_test])))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y_train = np.array([label_map[y] for y in y_train])
    y_test = np.array([label_map[y] for y in y_test])
    
    label_dict = LOCOMOTION_LABELS if task == 'locomotion' else GESTURE_LABELS
    activity_labels = {label_map[k]: v for k, v in label_dict.items() if k in label_map}
    
    print(f"Loaded: X_train={X_train.shape}, X_test={X_test.shape}")
    print(f"Classes: {list(activity_labels.values())}")
    
    return {
        'X_train': X_train.astype(np.float32),
        'y_train': y_train,
        'X_test': X_test.astype(np.float32),
        'y_test': y_test,
        'activity_labels': activity_labels,
        'n_classes': len(activity_labels),
        'window_size': window_size,
        'n_channels': X_train.shape[2],
        'sampling_rate': 30
    }


if __name__ == "__main__":
    data = load_opportunity(task='locomotion', sensor_config='acc_gyro')
    print(f"\nDataset summary:")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Window size: {data['window_size']}")
    print(f"  Channels: {data['n_channels']}")
    print(f"  Classes: {data['n_classes']}")
