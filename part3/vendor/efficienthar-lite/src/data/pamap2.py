"""
PAMAP2 Physical Activity Monitoring Dataset Loader

The PAMAP2 dataset contains data from 9 subjects performing 18 activities
(12 in protocol, 6 optional).

Sensors: 3 IMUs (hand, chest, ankle) each with:
- Accelerometer (3-axis, 16g range)
- Accelerometer (3-axis, 6g range)  
- Gyroscope (3-axis)
- Magnetometer (3-axis)
- Temperature
Plus heart rate monitor

Sampling rate: 100 Hz
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List


# Activity labels (protocol activities)
ACTIVITY_LABELS = {
    1: 'lying',
    2: 'sitting',
    3: 'standing',
    4: 'walking',
    5: 'running',
    6: 'cycling',
    7: 'Nordic walking',
    9: 'watching TV',
    10: 'computer work',
    11: 'car driving',
    12: 'ascending stairs',
    13: 'descending stairs',
    16: 'vacuum cleaning',
    17: 'ironing',
    18: 'folding laundry',
    19: 'house cleaning',
    20: 'playing soccer',
    24: 'rope jumping',
    0: 'transient'  # Transition between activities
}

# Column structure:
# 0: timestamp
# 1: activityID
# 2: heart rate
# IMU hand (columns 3-19): temp, acc16g(3), acc6g(3), gyro(3), mag(3), orientation(4)
# IMU chest (columns 20-36): same structure
# IMU ankle (columns 37-53): same structure

# Useful column indices for each IMU
def get_imu_columns(start_col: int) -> Dict[str, List[int]]:
    """Get column indices for an IMU starting at start_col."""
    return {
        'temp': [start_col],
        'acc_16g': [start_col + 1, start_col + 2, start_col + 3],
        'acc_6g': [start_col + 4, start_col + 5, start_col + 6],
        'gyro': [start_col + 7, start_col + 8, start_col + 9],
        'mag': [start_col + 10, start_col + 11, start_col + 12],
    }

HAND_COLS = get_imu_columns(3)
CHEST_COLS = get_imu_columns(20)
ANKLE_COLS = get_imu_columns(37)


def load_pamap2_subject(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load data for a single subject, handling NaN values."""
    data = np.loadtxt(filepath, delimiter=' ')
    
    # Activity ID is column 1
    y = data[:, 1].astype(int)
    
    # Remove timestamp, activity, and heart rate columns
    # Keep only IMU data (columns 3-53)
    X = data[:, 3:54]
    
    # Handle NaN values by interpolation or zero-filling
    for col in range(X.shape[1]):
        col_data = X[:, col]
        nan_mask = np.isnan(col_data)
        if nan_mask.any():
            # Linear interpolation for NaN values
            valid_indices = np.where(~nan_mask)[0]
            if len(valid_indices) > 0:
                X[nan_mask, col] = np.interp(
                    np.where(nan_mask)[0],
                    valid_indices,
                    col_data[valid_indices]
                )
            else:
                X[:, col] = 0
    
    return X, y


def segment_data(
    X: np.ndarray, 
    y: np.ndarray,
    window_size: int = 256,  # 2.56s at 100Hz
    step_size: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment continuous data into windows."""
    n_samples = len(X)
    windows_X = []
    windows_y = []
    
    for start in range(0, n_samples - window_size + 1, step_size):
        end = start + window_size
        window_X = X[start:end]
        window_y = y[start:end]
        
        # Use majority label, skip transient (0)
        labels, counts = np.unique(window_y, return_counts=True)
        majority_label = labels[np.argmax(counts)]
        
        # Skip transient activity and ensure >50% of window has same label
        if majority_label != 0 and counts[np.argmax(counts)] > window_size * 0.5:
            windows_X.append(window_X)
            windows_y.append(majority_label)
    
    if len(windows_X) == 0:
        return np.array([]), np.array([])
    
    return np.array(windows_X), np.array(windows_y)


def load_pamap2(
    data_dir: str = "datasets",
    window_size: int = 256,
    step_size: int = 128,
    test_subjects: List[int] = [105, 106],
    sensor_config: str = 'acc_gyro',
    include_optional: bool = False,
    downsample: int = 2  # Downsample from 100Hz to 50Hz
) -> Dict:
    """
    Load PAMAP2 dataset.
    
    Args:
        data_dir: Directory containing the dataset
        window_size: Window size for segmentation (at original 100Hz)
        step_size: Step size for sliding window
        test_subjects: Subject IDs for testing (101-109)
        sensor_config: Which sensors to use:
            - 'all': All IMU channels (51 channels)
            - 'acc_gyro': Accelerometer (16g) + Gyroscope from all IMUs (18 channels)
            - 'hand': Hand IMU only
            - 'chest': Chest IMU only
            - 'ankle': Ankle IMU only
            - 'acc_only': Only accelerometers (9 channels)
        include_optional: Whether to include optional protocol files
        downsample: Downsampling factor (2 = 50Hz output)
        
    Returns:
        Dictionary with X_train, y_train, X_test, y_test, etc.
    """
    dataset_path = Path(data_dir) / "PAMAP2_Dataset"
    protocol_path = dataset_path / "Protocol"
    
    if not protocol_path.exists():
        raise FileNotFoundError(
            f"PAMAP2 dataset not found at {dataset_path}. "
            "Please download from: https://archive.ics.uci.edu/ml/datasets/PAMAP2+Physical+Activity+Monitoring"
        )
    
    print("Loading PAMAP2 dataset...")
    
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    # Get subject files
    subject_files = list(protocol_path.glob("subject*.dat"))
    
    if include_optional:
        optional_path = dataset_path / "Optional"
        if optional_path.exists():
            subject_files.extend(optional_path.glob("subject*.dat"))
    
    for filepath in sorted(subject_files):
        subject_id = int(filepath.stem.replace('subject', ''))
        
        X_raw, y_raw = load_pamap2_subject(str(filepath))
        
        # Downsample if requested
        if downsample > 1:
            X_raw = X_raw[::downsample]
            y_raw = y_raw[::downsample]
            actual_window = window_size // downsample
            actual_step = step_size // downsample
        else:
            actual_window = window_size
            actual_step = step_size
        
        X_windows, y_windows = segment_data(X_raw, y_raw, actual_window, actual_step)
        
        if len(X_windows) == 0:
            print(f"Warning: No valid windows for subject {subject_id}")
            continue
        
        print(f"  Subject {subject_id}: {len(X_windows)} windows")
        
        if subject_id in test_subjects:
            all_X_test.append(X_windows)
            all_y_test.append(y_windows)
        else:
            all_X_train.append(X_windows)
            all_y_train.append(y_windows)
    
    if not all_X_train or not all_X_test:
        raise ValueError("No data loaded. Check dataset path and subject IDs.")
    
    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    X_test = np.concatenate(all_X_test, axis=0)
    y_test = np.concatenate(all_y_test, axis=0)
    
    # Select channels based on sensor config
    if sensor_config == 'acc_gyro':
        # 16g accelerometer + gyroscope from all 3 IMUs
        channels = (
            HAND_COLS['acc_16g'] + HAND_COLS['gyro'] +
            CHEST_COLS['acc_16g'] + CHEST_COLS['gyro'] +
            ANKLE_COLS['acc_16g'] + ANKLE_COLS['gyro']
        )
    elif sensor_config == 'hand':
        channels = (HAND_COLS['acc_16g'] + HAND_COLS['acc_6g'] + 
                   HAND_COLS['gyro'] + HAND_COLS['mag'])
    elif sensor_config == 'chest':
        channels = (CHEST_COLS['acc_16g'] + CHEST_COLS['acc_6g'] + 
                   CHEST_COLS['gyro'] + CHEST_COLS['mag'])
    elif sensor_config == 'ankle':
        channels = (ANKLE_COLS['acc_16g'] + ANKLE_COLS['acc_6g'] + 
                   ANKLE_COLS['gyro'] + ANKLE_COLS['mag'])
    elif sensor_config == 'acc_only':
        channels = (HAND_COLS['acc_16g'] + CHEST_COLS['acc_16g'] + 
                   ANKLE_COLS['acc_16g'])
    else:  # 'all'
        channels = list(range(51))
    
    # Adjust channel indices (data starts at column 3 but we removed first 3)
    adjusted_channels = [c - 3 for c in channels]
    X_train = X_train[:, :, adjusted_channels]
    X_test = X_test[:, :, adjusted_channels]
    
    # Remap labels to be contiguous
    unique_labels = sorted(np.unique(np.concatenate([y_train, y_test])))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y_train = np.array([label_map[y] for y in y_train])
    y_test = np.array([label_map[y] for y in y_test])
    
    activity_labels = {label_map[k]: v for k, v in ACTIVITY_LABELS.items() if k in label_map}
    
    print(f"Loaded: X_train={X_train.shape}, X_test={X_test.shape}")
    print(f"Classes: {list(activity_labels.values())}")
    
    return {
        'X_train': X_train.astype(np.float32),
        'y_train': y_train,
        'X_test': X_test.astype(np.float32),
        'y_test': y_test,
        'activity_labels': activity_labels,
        'n_classes': len(activity_labels),
        'window_size': X_train.shape[1],
        'n_channels': X_train.shape[2],
        'sampling_rate': 100 // downsample
    }


if __name__ == "__main__":
    data = load_pamap2(sensor_config='acc_gyro')
    print(f"\nDataset summary:")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Window size: {data['window_size']}")
    print(f"  Channels: {data['n_channels']}")
    print(f"  Classes: {data['n_classes']}")
