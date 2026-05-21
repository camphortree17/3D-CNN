# config.py

from dataclasses import dataclass


@dataclass
class CDAEmbeddingerConfig:
    """
    CDAEmbeddinger 配置

    参数说明：
    - in_channels: 输入通道数
    - input_height / input_width: 输入尺寸（用于动态计算 flatten_dim）
    - num_filters: 第一层卷积通道数
    - kernel_size: 卷积核大小
    - pool_size / pool_stride: 池化参数
    - dense_size: 中间特征维度
    - out_features: 输出 embedding 维度
    - dropout: dropout 概率
    - activation: 激活函数
    """

    in_channels: int = 3
    input_height: int = 128
    input_width: int = 128

    num_filters: int = 32
    kernel_size: int = 3
    pool_size: int = 2
    pool_stride: int = 2

    dense_size: int = 256
    out_features: int = 512

    dropout: float = 0.2
    activation: str = "relu"