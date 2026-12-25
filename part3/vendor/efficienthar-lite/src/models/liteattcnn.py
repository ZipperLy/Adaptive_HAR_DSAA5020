"""
LiteAttCNN: Lightweight CNN for Human Activity Recognition

Architecture:
- Residual blocks with 2 convolutions each (doubles effective depth)
- Depthwise separable convolutions for efficiency
- Configurable attention modules (channel/temporal/dual/none)
- 1x1 projection shortcuts for channel mismatch
- Configurable for single-exit or multi-exit inference
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Tuple, Optional, List

from .attention import get_attention_layer


def res_block(x, filters: int, kernel_size: int, name: str,
              use_separable: bool = True, attention_type: str = 'none',
              attention_reduction: int = 4):
    """
    Residual convolutional block with 2 convolutions.
    
    Structure:
        input -> Conv1 -> BN -> ReLU -> Conv2 -> BN -> Add -> ReLU -> [Attention] -> MaxPool
          |                                        ^
          +-------- [1x1 projection if needed] ----+
    
    Doubles effective spatial depth vs single-conv blocks.
    Residual connection stabilizes training for wider models.
    """
    shortcut = x
    in_filters = x.shape[-1]
    
    # --- Conv 1 ---
    if use_separable:
        x = layers.SeparableConv1D(
            filters, kernel_size,
            padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            name=f'{name}_sepconv1'
        )(x)
    else:
        x = layers.Conv1D(
            filters, kernel_size,
            padding='same',
            kernel_initializer='he_normal',
            name=f'{name}_conv1'
        )(x)
    x = layers.BatchNormalization(name=f'{name}_bn1')(x)
    x = layers.ReLU(name=f'{name}_relu1')(x)
    
    # --- Conv 2 ---
    if use_separable:
        x = layers.SeparableConv1D(
            filters, kernel_size,
            padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            name=f'{name}_sepconv2'
        )(x)
    else:
        x = layers.Conv1D(
            filters, kernel_size,
            padding='same',
            kernel_initializer='he_normal',
            name=f'{name}_conv2'
        )(x)
    x = layers.BatchNormalization(name=f'{name}_bn2')(x)
    
    # --- Residual connection ---
    if in_filters != filters:
        # 1x1 projection to match channels
        shortcut = layers.Conv1D(
            filters, 1,
            padding='same',
            kernel_initializer='he_normal',
            name=f'{name}_proj'
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f'{name}_proj_bn')(shortcut)
    
    x = layers.Add(name=f'{name}_add')([x, shortcut])
    x = layers.ReLU(name=f'{name}_relu2')(x)
    
    # --- Attention ---
    attn = get_attention_layer(attention_type, attention_reduction, name=f'{name}_attention')
    if attn is not None:
        x = attn(x)
    
    # --- Downsample ---
    x = layers.MaxPooling1D(pool_size=2, name=f'{name}_pool')(x)
    
    return x


def build_liteattcnn(
    input_shape: Tuple[int, int],
    num_classes: int,
    filters: List[int] = [40, 80, 160],
    kernel_sizes: List[int] = [5, 5, 5],
    attention_type: str = 'none',
    attention_reduction: int = 8,
    dropout_rate: float = 0.4,
    name: str = 'LiteAttCNN'
) -> Model:
    """
    Build the LiteAttCNN model with residual blocks.
    
    Each block has 2 convolutions + residual shortcut, giving
    6 effective spatial layers instead of 3.
    """
    inputs = layers.Input(shape=input_shape, name='input')
    
    # Block 1: Standard Conv (to expand channels from input)
    x = res_block(
        inputs,
        filters=filters[0],
        kernel_size=kernel_sizes[0],
        name='block1',
        use_separable=False,
        attention_type=attention_type,
        attention_reduction=attention_reduction
    )
    
    # Block 2: Separable Conv
    x = res_block(
        x,
        filters=filters[1],
        kernel_size=kernel_sizes[1],
        name='block2',
        use_separable=True,
        attention_type=attention_type,
        attention_reduction=attention_reduction
    )
    
    # Block 3: Separable Conv
    x = res_block(
        x,
        filters=filters[2],
        kernel_size=kernel_sizes[2],
        name='block3',
        use_separable=True,
        attention_type=attention_type,
        attention_reduction=attention_reduction
    )
    
    # Classification Head
    x = layers.GlobalAveragePooling1D(name='global_pool')(x)
    x = layers.Dropout(dropout_rate, name='dropout')(x)
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        kernel_initializer='glorot_uniform',
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name=name)
    return model


def build_liteattcnn_multi_exit(
    input_shape: Tuple[int, int],
    num_classes: int,
    filters: List[int] = [40, 80, 160],
    kernel_sizes: List[int] = [5, 5, 5],
    attention_type: str = 'none',
    attention_reduction: int = 8,
    exit_hidden_dims: List[int] = [40, 80],
    exit_dropout: float = 0.3,
    final_dropout: float = 0.4,
    name: str = 'LiteAttCNN_MultiExit'
) -> Model:
    """
    Build LiteAttCNN with residual blocks and multiple exit points.
    
    Each block has 2 convolutions + residual shortcut.
    Exit classifiers branch off after each block's pooling layer.
    """
    inputs = layers.Input(shape=input_shape, name='input')
    
    # ==================== Block 1 ====================
    shortcut1 = inputs
    
    x = layers.Conv1D(
        filters[0], kernel_sizes[0],
        padding='same',
        kernel_initializer='he_normal',
        name='block1_conv1'
    )(inputs)
    x = layers.BatchNormalization(name='block1_bn1')(x)
    x = layers.ReLU(name='block1_relu1')(x)
    
    x = layers.Conv1D(
        filters[0], kernel_sizes[0],
        padding='same',
        kernel_initializer='he_normal',
        name='block1_conv2'
    )(x)
    x = layers.BatchNormalization(name='block1_bn2')(x)
    
    # Projection shortcut (input channels -> filters[0])
    shortcut1 = layers.Conv1D(
        filters[0], 1,
        padding='same',
        kernel_initializer='he_normal',
        name='block1_proj'
    )(shortcut1)
    shortcut1 = layers.BatchNormalization(name='block1_proj_bn')(shortcut1)
    
    x = layers.Add(name='block1_add')([x, shortcut1])
    x = layers.ReLU(name='block1_relu2')(x)
    
    attn1 = get_attention_layer(attention_type, attention_reduction, name='block1_attention')
    if attn1 is not None:
        x = attn1(x)
    
    x = layers.MaxPooling1D(pool_size=2, name='block1_pool')(x)
    
    # Exit 1: Early exit with hidden layer
    exit1_feat = layers.GlobalAveragePooling1D(name='exit1_gap')(x)
    exit1_hidden = layers.Dense(
        exit_hidden_dims[0],
        activation='relu',
        kernel_initializer='he_normal',
        name='exit1_hidden'
    )(exit1_feat)
    exit1_hidden = layers.Dropout(exit_dropout, name='exit1_dropout')(exit1_hidden)
    exit1 = layers.Dense(
        num_classes,
        activation='softmax',
        name='exit1'
    )(exit1_hidden)
    
    # ==================== Block 2 ====================
    shortcut2 = x
    
    x = layers.SeparableConv1D(
        filters[1], kernel_sizes[1],
        padding='same',
        depthwise_initializer='he_normal',
        pointwise_initializer='he_normal',
        name='block2_sepconv1'
    )(x)
    x = layers.BatchNormalization(name='block2_bn1')(x)
    x = layers.ReLU(name='block2_relu1')(x)
    
    x = layers.SeparableConv1D(
        filters[1], kernel_sizes[1],
        padding='same',
        depthwise_initializer='he_normal',
        pointwise_initializer='he_normal',
        name='block2_sepconv2'
    )(x)
    x = layers.BatchNormalization(name='block2_bn2')(x)
    
    # Projection shortcut (filters[0] -> filters[1])
    shortcut2 = layers.Conv1D(
        filters[1], 1,
        padding='same',
        kernel_initializer='he_normal',
        name='block2_proj'
    )(shortcut2)
    shortcut2 = layers.BatchNormalization(name='block2_proj_bn')(shortcut2)
    
    x = layers.Add(name='block2_add')([x, shortcut2])
    x = layers.ReLU(name='block2_relu2')(x)
    
    attn2 = get_attention_layer(attention_type, attention_reduction, name='block2_attention')
    if attn2 is not None:
        x = attn2(x)
    
    x = layers.MaxPooling1D(pool_size=2, name='block2_pool')(x)
    
    # Exit 2: Mid-level exit with hidden layer
    exit2_feat = layers.GlobalAveragePooling1D(name='exit2_gap')(x)
    exit2_hidden = layers.Dense(
        exit_hidden_dims[1],
        activation='relu',
        kernel_initializer='he_normal',
        name='exit2_hidden'
    )(exit2_feat)
    exit2_hidden = layers.Dropout(exit_dropout, name='exit2_dropout')(exit2_hidden)
    exit2 = layers.Dense(
        num_classes,
        activation='softmax',
        name='exit2'
    )(exit2_hidden)
    
    # ==================== Block 3 ====================
    shortcut3 = x
    
    x = layers.SeparableConv1D(
        filters[2], kernel_sizes[2],
        padding='same',
        depthwise_initializer='he_normal',
        pointwise_initializer='he_normal',
        name='block3_sepconv1'
    )(x)
    x = layers.BatchNormalization(name='block3_bn1')(x)
    x = layers.ReLU(name='block3_relu1')(x)
    
    x = layers.SeparableConv1D(
        filters[2], kernel_sizes[2],
        padding='same',
        depthwise_initializer='he_normal',
        pointwise_initializer='he_normal',
        name='block3_sepconv2'
    )(x)
    x = layers.BatchNormalization(name='block3_bn2')(x)
    
    # Projection shortcut (filters[1] -> filters[2])
    shortcut3 = layers.Conv1D(
        filters[2], 1,
        padding='same',
        kernel_initializer='he_normal',
        name='block3_proj'
    )(shortcut3)
    shortcut3 = layers.BatchNormalization(name='block3_proj_bn')(shortcut3)
    
    x = layers.Add(name='block3_add')([x, shortcut3])
    x = layers.ReLU(name='block3_relu2')(x)
    
    attn3 = get_attention_layer(attention_type, attention_reduction, name='block3_attention')
    if attn3 is not None:
        x = attn3(x)
    
    # Exit 3 (Final): Full model prediction
    exit3_feat = layers.GlobalAveragePooling1D(name='exit3_gap')(x)
    exit3_feat = layers.Dropout(final_dropout, name='exit3_dropout')(exit3_feat)
    exit3 = layers.Dense(
        num_classes,
        activation='softmax',
        name='exit3'
    )(exit3_feat)
    
    model = Model(inputs, [exit1, exit2, exit3], name=name)
    return model


class LiteAttCNNConfig:
    """
    Configuration class for LiteAttCNN models.
    
    Filter widths are narrower than a non-residual model with the same
    param budget because each block now has 2 convolutions + projection
    shortcut (6 spatial layers instead of 3).
    """
    
    # Tiny configuration — fits 128KB+ Flash MCUs (STM32F401, STM32L432)
    # ~39K multi params, ~57KB Flash
    TINY = {
        'filters': [24, 48, 96],
        'kernel_sizes': [3, 5, 5],
        'attention_type': 'none',
        'attention_reduction': 4,
        'dropout_rate': 0.3,
        'exit_hidden_dims': [24, 48],
        'exit_dropout': 0.2,
    }
    
    # Default configuration — fits 256KB+ Flash MCUs (STM32F411, STM32L476)
    # ~98K multi params, ~144KB Flash
    DEFAULT = {
        'filters': [40, 80, 160],
        'kernel_sizes': [5, 5, 5],
        'attention_type': 'none',
        'attention_reduction': 8,
        'dropout_rate': 0.4,
        'exit_hidden_dims': [40, 80],
        'exit_dropout': 0.3,
    }
    
    # Large configuration — fits 512KB+ Flash MCUs (STM32G474, nRF52840, STM32H7)
    # ~290K multi params, ~425KB Flash
    LARGE = {
        'filters': [80, 160, 240],
        'kernel_sizes': [5, 7, 7],
        'attention_type': 'none',
        'attention_reduction': 8,
        'dropout_rate': 0.5,
        'exit_hidden_dims': [80, 160],
        'exit_dropout': 0.3,
    }


def create_model(
    input_shape: Tuple[int, int],
    num_classes: int,
    config: str = 'default',
    multi_exit: bool = False
) -> Model:
    """
    Factory function to create LiteAttCNN models.
    """
    configs = {
        'default': LiteAttCNNConfig.DEFAULT,
        'tiny': LiteAttCNNConfig.TINY,
        'large': LiteAttCNNConfig.LARGE,
    }
    
    cfg = configs.get(config.lower(), LiteAttCNNConfig.DEFAULT)
    
    if multi_exit:
        return build_liteattcnn_multi_exit(
            input_shape=input_shape,
            num_classes=num_classes,
            **{k: v for k, v in cfg.items() if k != 'dropout_rate'},
            final_dropout=cfg['dropout_rate']
        )
    else:
        single_exit_cfg = {k: v for k, v in cfg.items() 
                          if k not in ('exit_hidden_dims', 'exit_dropout')}
        return build_liteattcnn(
            input_shape=input_shape,
            num_classes=num_classes,
            **single_exit_cfg
        )


if __name__ == '__main__':
    import numpy as np
    
    model = create_model((128, 6), 6, config='default', multi_exit=False)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    dummy_input = np.random.randn(1, 128, 6).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    print(f"Output shape: {output.shape}")
    
    print("\n" + "="*60)
    
    model_me = create_model((128, 6), 6, config='default', multi_exit=True)
    model_me.summary()
    print(f"\nTotal parameters: {model_me.count_params():,}")
    
    outputs = model_me.predict(dummy_input, verbose=0)
    print(f"Exit 1 shape: {outputs[0].shape}")
    print(f"Exit 2 shape: {outputs[1].shape}")
    print(f"Exit 3 shape: {outputs[2].shape}")
