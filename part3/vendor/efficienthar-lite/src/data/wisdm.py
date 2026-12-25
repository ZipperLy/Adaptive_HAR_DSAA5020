"""
WISDM Dataset Loader

The WISDM (Wireless Sensor Data Mining) dataset contains accelerometer and 
gyroscope data from smartphone and smartwatch worn by 51 subjects performing
18 activities.

Sensors: Phone (pocket) and Watch (wrist)
Each sensor: Accelerometer (3-axis) + Gyroscope (3-axis)
Sampling rate: 20 Hz
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
import re


ACTIVITY_LABELS = {
    'A': 'walking',
    'B': 'jogging', 
    'C': 'stairs',
    'D': 'sitting',
    'E': 'standing',
    'F': 'typing',
    'G': 'brushing teeth',
    'H': 'eating soup',
    'I': 'eating chips',
    'J': 'eating pasta',
    'K': 'drinking',
    'L': 'eating sandwich',
    'M': 'kicking',
    'O': 'catching',
    'P': 'dribbling',
    'Q': 'writing',
    'R': 'clapping',
    'S': 'folding clothes'
}


def parse_wisdm_file(filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse a WISDM raw data file.
    
    Returns:
        timestamps: array of timestamps
        values: array of (x, y, z) values
        activities: array of activity labels (as strings)
    """
    timestamps = []
    values = []
    activities = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Handle semicolon-separated entries and trailing semicolons
            parts = line.replace(';', '').split(',')
            if len(parts) < 6:
                continue
            
            try:
                subject_id = int(parts[0])
                activity = parts[1]
                timestamp = int(parts[2])
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5].rstrip(';'))
                
                timestamps.append(timestamp)
                values.append([x, y, z])
                activities.append(activity)
            except (ValueError, IndexError):
                continue
    
    return np.array(timestamps), np.array(values), np.array(activities)


def load_wisdm_subject(
    data_dir: Path,
    subject_id: int,
    device: str = 'phone',
    sensor: str = 'accel'
) -> Tuple[np.ndarray, np.ndarray]:
    """Load data for a single subject, device, and sensor type."""
    
    # Try different file naming conventions
    filename_patterns = [
        f"data_{subject_id}_{sensor}_{device}.txt",
        f"data_{subject_id:04d}_{sensor}_{device}.txt",
    ]
    
    raw_dir = data_dir / "raw" / device / sensor
    
    for pattern in filename_patterns:
        filepath = raw_dir / pattern
        if filepath.exists():
            _, values, activities = parse_wisdm_file(str(filepath))
            return values, activities
    
    return np.array([]), np.array([])


def segment_data(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int = 128,
    step_size: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment continuous data into windows."""
    if len(X) == 0:
        return np.array([]), np.array([])
    
    windows_X = []
    windows_y = []
    
    for start in range(0, len(X) - window_size + 1, step_size):
        end = start + window_size
        window_X = X[start:end]
        window_y = y[start:end]
        
        # Use majority label
        labels, counts = np.unique(window_y, return_counts=True)
        majority_label = labels[np.argmax(counts)]
        
        # Require >50% consistency
        if counts[np.argmax(counts)] > window_size * 0.5:
            windows_X.append(window_X)
            windows_y.append(majority_label)
    
    if len(windows_X) == 0:
        return np.array([]), np.array([])
    
    return np.array(windows_X), np.array(windows_y)


def load_wisdm(
    data_dir: str = "datasets",
    window_size: int = 128,
    step_size: int = 64,
    test_subjects: List[int] = [1646, 1647, 1648, 1649, 1650],
    device: str = 'phone',
    sensor_config: str = 'acc_gyro'
) -> Dict:
    """
    Load WISDM dataset.
    
    Args:
        data_dir: Directory containing the dataset
        window_size: Window size for segmentation
        step_size: Step size for sliding window
        test_subjects: Subject IDs for testing (1600-1650)
        device: 'phone', 'watch', or 'both'
        sensor_config: 'accel', 'gyro', or 'acc_gyro'
        
    Returns:
        Dictionary with X_train, y_train, X_test, y_test, etc.
    """
    dataset_path = Path(data_dir) / "wisdm-dataset"
    
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"WISDM dataset not found at {dataset_path}. "
            "Please download from: https://www.cis.fordham.edu/wisdm/dataset.php"
        )
    
    print("Loading WISDM dataset...")
    
    # Get list of subjects from available files
    raw_dir = dataset_path / "raw" / "phone" / "accel"
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
    
    subject_files = list(raw_dir.glob("data_*_accel_phone.txt"))
    subject_ids = []
    for f in subject_files:
        match = re.search(r'data_(\d+)_', f.name)
        if match:
            subject_ids.append(int(match.group(1)))
    subject_ids = sorted(set(subject_ids))
    
    print(f"Found {len(subject_ids)} subjects")
    
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    devices = ['phone', 'watch'] if device == 'both' else [device]
    sensors = []
    if sensor_config in ['accel', 'acc_gyro']:
        sensors.append('accel')
    if sensor_config in ['gyro', 'acc_gyro']:
        sensors.append('gyro')
    
    for subject_id in subject_ids:
        subject_data = []
        
        for dev in devices:
            for sens in sensors:
                values, activities = load_wisdm_subject(
                    dataset_path, subject_id, dev, sens
                )
                if len(values) > 0:
                    subject_data.append((values, activities))
        
        if not subject_data:
            continue
        
        # Combine sensors (assuming they're aligned)
        # For simplicity, just use the first sensor combination found
        # In practice, you'd want to align timestamps
        X_raw, y_raw = subject_data[0]
        
        if len(subject_data) > 1:
            # Try to combine multiple sensors
            min_len = min(len(d[0]) for d in subject_data)
            X_combined = np.concatenate([d[0][:min_len] for d in subject_data], axis=1)
            y_raw = subject_data[0][1][:min_len]
            X_raw = X_combined
        
        X_windows, y_windows = segment_data(X_raw, y_raw, window_size, step_size)
        
        if len(X_windows) == 0:
            continue
        
        if subject_id in test_subjects:
            all_X_test.append(X_windows)
            all_y_test.append(y_windows)
        else:
            all_X_train.append(X_windows)
            all_y_train.append(y_windows)
    
    if not all_X_train:
        raise ValueError("No training data loaded")
    
    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    
    if all_X_test:
        X_test = np.concatenate(all_X_test, axis=0)
        y_test = np.concatenate(all_y_test, axis=0)
    else:
        # If no test subjects found, split from training
        print("Warning: No test subjects found, splitting from training data")
        split_idx = int(0.8 * len(X_train))
        X_test = X_train[split_idx:]
        y_test = y_train[split_idx:]
        X_train = X_train[:split_idx]
        y_train = y_train[:split_idx]
    
    # Convert string labels to integers
    unique_labels = sorted(set(np.concatenate([y_train, y_test])))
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
        'window_size': window_size,
        'n_channels': X_train.shape[2],
        'sampling_rate': 20
    }


if __name__ == "__main__":
    data = load_wisdm(sensor_config='acc_gyro')
    print(f"\nDataset summary:")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Window size: {data['window_size']}")
    print(f"  Channels: {data['n_channels']}")
    print(f"  Classes: {data['n_classes']}")
