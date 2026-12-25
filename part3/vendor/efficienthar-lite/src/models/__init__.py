"""
EfficientHAR-Lite Models

Components:
- LiteAttCNN: Lightweight residual CNN architecture
- Attention: Configurable attention modules (channel/temporal/dual/none)
- MultiExitTrainer: Training utilities for multi-exit models
- Quantization: INT8 conversion utilities
"""

from .attention import ChannelAttention, TemporalAttention, DualAttention, get_attention_layer, ATTENTION_TYPES
from .liteattcnn import (
    build_liteattcnn,
    build_liteattcnn_multi_exit,
    create_model,
    LiteAttCNNConfig
)
from .training import (
    TrainingConfig,
    MultiExitTrainer,
    AdaptiveInference,
    WarmupCosineSchedule,
    train_model,
    set_seed
)
from .quantization import (
    convert_to_tflite_int8,
    convert_to_tflite_dynamic,
    quantize_and_evaluate,
    TFLiteEvaluator,
    generate_c_header
)

__all__ = [
    # Attention
    'ChannelAttention',
    'TemporalAttention',
    'DualAttention',
    'get_attention_layer',
    'ATTENTION_TYPES',
    
    # Models
    'build_liteattcnn',
    'build_liteattcnn_multi_exit',
    'create_model',
    'LiteAttCNNConfig',
    
    # Training
    'TrainingConfig',
    'MultiExitTrainer',
    'AdaptiveInference',
    'train_model',
    'set_seed',
    
    # Quantization
    'convert_to_tflite_int8',
    'convert_to_tflite_dynamic',
    'quantize_and_evaluate',
    'TFLiteEvaluator',
    'generate_c_header',
]
