"""
Attention Modules for EfficientHAR-Lite

Supports:
- Channel Attention (SE-style): Weights channels by importance (+2.14% validated)
- Temporal Attention: Weights time steps by importance (for ablation)
- None: No attention (baseline)
"""

import tensorflow as tf
from tensorflow.keras import layers


# Valid attention types for CLI and config
ATTENTION_TYPES = ('channel', 'temporal', 'dual', 'none')


def get_attention_layer(attention_type: str, reduction_ratio: int = 4, name: str = 'attention'):
    """
    Factory function to create an attention layer.

    Args:
        attention_type: One of 'channel', 'temporal', 'dual', 'none'
        reduction_ratio: Bottleneck reduction ratio
        name: Layer name

    Returns:
        A Keras layer, or None if attention_type is 'none'
    """
    if attention_type == 'channel':
        return ChannelAttention(reduction_ratio=reduction_ratio, name=name)
    elif attention_type == 'temporal':
        return TemporalAttention(reduction_ratio=reduction_ratio, name=name)
    elif attention_type == 'dual':
        return DualAttention(reduction_ratio=reduction_ratio, name=name)
    elif attention_type == 'none':
        return None
    else:
        raise ValueError(
            f"Unknown attention type '{attention_type}'. "
            f"Must be one of {ATTENTION_TYPES}"
        )


@tf.keras.utils.register_keras_serializable(package='EfficientHAR')
class ChannelAttention(layers.Layer):
    """
    Squeeze-and-Excitation style channel attention.
    
    Learns to weight different sensor channels based on their importance
    for activity classification.
    
    Args:
        reduction_ratio: Reduction ratio for the bottleneck (default: 4)
    """
    
    def __init__(self, reduction_ratio: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        channels = input_shape[-1]
        reduced_dim = max(channels // self.reduction_ratio, 4)
        
        # Squeeze: Global Average Pooling is done in call()
        # Excitation: Two FC layers
        self.fc1 = layers.Dense(
            reduced_dim, 
            activation='relu',
            kernel_initializer='he_normal',
            name=f'{self.name}_fc1'
        )
        self.fc2 = layers.Dense(
            channels, 
            activation='sigmoid',
            kernel_initializer='glorot_uniform',
            name=f'{self.name}_fc2'
        )
        
        super().build(input_shape)
        
    def call(self, inputs, training=None):
        # inputs shape: (batch, time_steps, channels)
        
        # Squeeze: Global average pooling across time dimension
        # Output shape: (batch, channels)
        squeeze = tf.reduce_mean(inputs, axis=1)
        
        # Excitation: FC -> ReLU -> FC -> Sigmoid
        excite = self.fc1(squeeze)  # (batch, reduced_dim)
        excite = self.fc2(excite)   # (batch, channels)
        
        # Reshape for broadcasting: (batch, 1, channels)
        excite = tf.expand_dims(excite, axis=1)
        
        # Scale input channels
        return inputs * excite
    
    def get_config(self):
        config = super().get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package='EfficientHAR')
class TemporalAttention(layers.Layer):
    """
    Temporal attention module — weights time steps by importance.
    
    Complementary to Channel Attention: instead of weighting *which* sensor
    channels matter, this weights *when* in the time window matters most.
    
    Args:
        reduction_ratio: Reduction ratio for the bottleneck (default: 4)
    """
    
    def __init__(self, reduction_ratio: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        time_steps = input_shape[1]
        reduced_dim = max(time_steps // self.reduction_ratio, 4)
        
        self.fc1 = layers.Dense(
            reduced_dim,
            activation='relu',
            kernel_initializer='he_normal',
            name=f'{self.name}_fc1'
        )
        self.fc2 = layers.Dense(
            time_steps,
            activation='sigmoid',
            kernel_initializer='glorot_uniform',
            name=f'{self.name}_fc2'
        )
        
        super().build(input_shape)
        
    def call(self, inputs, training=None):
        # inputs: (batch, time, channels)
        
        # Squeeze: Average across channels -> (batch, time)
        squeeze = tf.reduce_mean(inputs, axis=-1)
        
        # Excitation: Learn temporal importance
        excite = self.fc1(squeeze)
        excite = self.fc2(excite)
        
        # Reshape: (batch, time, 1)
        excite = tf.expand_dims(excite, axis=-1)
        
        return inputs * excite
    
    def get_config(self):
        config = super().get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package='EfficientHAR')
class DualAttention(layers.Layer):
    """
    Dual attention: sequential channel + temporal attention.
    
    Applies channel attention first (reweight which sensor axes matter),
    then temporal attention (reweight which time steps matter).
    
    Args:
        reduction_ratio: Reduction ratio for both bottlenecks (default: 4)
    """
    
    def __init__(self, reduction_ratio: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        self.channel_attn = ChannelAttention(
            reduction_ratio=self.reduction_ratio,
            name=f'{self.name}_channel'
        )
        self.temporal_attn = TemporalAttention(
            reduction_ratio=self.reduction_ratio,
            name=f'{self.name}_temporal'
        )
        self.channel_attn.build(input_shape)
        self.temporal_attn.build(input_shape)
        
        super().build(input_shape)
        
    def call(self, inputs, training=None):
        x = self.channel_attn(inputs, training=training)
        x = self.temporal_attn(x, training=training)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
