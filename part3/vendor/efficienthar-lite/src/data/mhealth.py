"""
MHEALTH Dataset Loader

The MHEALTH (Mobile Health) dataset contains body motion and vital signs 
recordings from 10 volunteers performing 12 physical activities.

Sensors placed on: chest, right wrist, left ankle
Each sensor provides: accelerometer (3-axis), gyroscope (3-axis), magnetometer (3-axis)
Plus: 2-lead ECG from chest sensor

Sampling rate: 50 Hz
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional


ACTIVITY_LABELS = {
    0: 'NULL',  # No activity
    1: 'Standing',
    2: 'Sitting', 
    3: 'Lying',
    4: 'Walking',
    5: 'Climbing stairs',
    6: 'Waist bends forward',
    7: 'Frontal elevation of arms',
    8: 'Knees bending (crouching)',
    9: 'Cycling',
    10: 'Jogging',
    11: 'Running',
    12: 'Jump front & back'
}

# Column indices in the data files
# Chest sensor: columns 0-4 (acc x,y,z + ECG 1,2)
# Note: Chest sensor has 5 columns (3 acc + 2 ECG), no gyro/mag
# Left ankle: columns 5-13 (acc x,y,z, gyro x,y,z, mag x,y,z)
# Right wrist: columns 14-22 (acc x,y,z, gyro x,y,z, mag x,y,z)
# Label: column 23

CHEST_ACC = [0, 1, 2]
CHEST_ECG = [3, 4]
ANKLE_ACC = [5, 6, 7]
ANKLE_GYRO = [8, 9, 10]
ANKLE_MAG = [11, 12, 13]
WRIST_ACC = [14, 15, 16]
WRIST_GYRO = [17, 18, 19]
WRIST_MAG = [20, 21, 22]
LABEL_COL = 23


def load_mhealth_subject(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load data for a single subject."""
    data = np.loadtxt(filepath)
    X = data[:, :23]  # All sensor columns
    y = data[:, 23].astype(int)  # Labels
    return X, y


def segment_data(
    X: np.ndarray, 
    y: np.ndarray,
    window_size: int = 128,
    step_size: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment continuous data into windows.
    
    Args:
        X: Continuous sensor data (n_samples, n_channels)
        y: Labels for each sample
        window_size: Size of each window
        step_size: Step between windows (for overlap)
        
    Returns:
        X_windows: (n_windows, window_size, n_channels)
        y_windows: (n_windows,) - majority label for each window
    """
    n_samples = len(X)
    windows_X = []
    windows_y = []
    
    for start in range(0, n_samples - window_size + 1, step_size):
        end = start + window_size
        window_X = X[start:end]
        window_y = y[start:end]
        
        # Use majority label for the window
        # Skip windows with NULL (0) as majority
        labels, counts = np.unique(window_y, return_counts=True)
        majority_label = labels[np.argmax(counts)]
        
        if majority_label != 0:  # Skip NULL activity
            windows_X.append(window_X)
            windows_y.append(majority_label)
    
    if len(windows_X) == 0:
        return np.array([]), np.array([])
    
    return np.array(windows_X), np.array(windows_y)


def load_mhealth(
    data_dir: str = "datasets",
    window_size: int = 128,
    step_size: int = 64,
    test_subjects: list = [9, 10],
    sensor_config: str = 'all'
) -> Dict:
    """
    Load MHEALTH dataset.
    
    Args:
        data_dir: Directory containing the dataset
        window_size: Window size for segmentation
        step_size: Step size for sliding window
        test_subjects: Subject IDs to use for testing (1-10)
        sensor_config: Which sensors to use:
            - 'all': All 23 channels
            - 'acc_gyro': Accelerometer + Gyroscope (12 channels)
            - 'wrist': Right wrist only (9 channels)
            - 'ankle': Left ankle only (9 channels)
            - 'wrist_acc_gyro': Wrist acc + gyro (6 channels)
            
    Returns:
        Dictionary with X_train, y_train, X_test, y_test, etc.
    """
    dataset_path = Path(data_dir) / "MHEALTHDATASET"
    
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"MHEALTH dataset not found at {dataset_path}. "
            "Please download from: https://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset"
        )
    
    print("Loading MHEALTH dataset...")
    
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    # Load each subject
    for subject_id in range(1, 11):
        filepath = dataset_path / f"mHealth_subject{subject_id}.log"
        if not filepath.exists():
            print(f"Warning: Subject {subject_id} file not found")
            continue
            
        X_raw, y_raw = load_mhealth_subject(str(filepath))
        X_windows, y_windows = segment_data(X_raw, y_raw, window_size, step_size)
        
        if len(X_windows) == 0:
            continue
            
        if subject_id in test_subjects:
            all_X_test.append(X_windows)
            all_y_test.append(y_windows)
        else:
            all_X_train.append(X_windows)
            all_y_train.append(y_windows)
    
    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    X_test = np.concatenate(all_X_test, axis=0)
    y_test = np.concatenate(all_y_test, axis=0)
    
    # Select channels based on sensor config
    if sensor_config == 'acc_gyro':
        # Ankle acc+gyro + Wrist acc+gyro
        channels = ANKLE_ACC + ANKLE_GYRO + WRIST_ACC + WRIST_GYRO
    elif sensor_config == 'wrist':
        channels = WRIST_ACC + WRIST_GYRO + WRIST_MAG
    elif sensor_config == 'ankle':
        channels = ANKLE_ACC + ANKLE_GYRO + ANKLE_MAG
    elif sensor_config == 'wrist_acc_gyro':
        channels = WRIST_ACC + WRIST_GYRO
    else:  # 'all'
        channels = list(range(23))
    
    X_train = X_train[:, :, channels]
    X_test = X_test[:, :, channels]
    
    # Remap labels to be contiguous (0 to n_classes-1)
    unique_labels = sorted(np.unique(np.concatenate([y_train, y_test])))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y_train = np.array([label_map[y] for y in y_train])
    y_test = np.array([label_map[y] for y in y_test])
    
    # Create activity labels dict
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
        'window_size': window_size,
        'n_channels': len(channels),
        'sampling_rate': 50
    }


if __name__ == "__main__":
    data = load_mhealth(sensor_config='wrist_acc_gyro')
    print(f"\nDataset summary:")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Window size: {data['window_size']}")
    print(f"  Channels: {data['n_channels']}")
    print(f"  Classes: {data['n_classes']}")
