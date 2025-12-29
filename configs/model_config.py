"""Model and Training Configuration."""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelConfig:
    """Configuration for the Video Performance Prediction model."""

    # Visual Tower
    video_input_dim: int = 1536
    visual_hidden_dim: int = 512
    num_transformer_layers: int = 4
    num_attention_heads: int = 8
    max_seq_len: int = 300

    # Context Tower
    num_continuous_features: int = 4
    categorical_dims: Dict[str, int] = field(
        default_factory=lambda: {"platform": 5, "time_bucket": 24}
    )
    context_embedding_dim: int = 16
    context_hidden_dim: int = 64
    context_output_dim: int = 128

    # Fusion
    fusion_hidden_dim: int = 256
    fusion_output_dim: int = 256

    # Output Heads
    num_buckets: int = 4

    # Regularization
    dropout: float = 0.1
    feature_dropout: float = 0.3


@dataclass
class TrainingConfig:
    """Configuration for training."""

    # Data
    batch_size: int = 32
    num_workers: int = 4
    train_samples: int = 10000
    val_samples: int = 2000

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_epochs: int = 100

    # Loss weights
    regression_weight: float = 1.0
    ranking_weight: float = 1.0
    bucketing_weight: float = 1.0
    ranking_margin: float = 0.5

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # Logging
    log_dir: str = "logs"
    log_every_n_steps: int = 100

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
