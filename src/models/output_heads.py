"""
Output Heads for Multi-Task Prediction.

Three output heads for different prediction tasks:
1. Regression: Predict continuous performance value
2. Ranking: Predict relative performance (pairwise comparison)
3. Bucketing: Classify into performance tiers

From PDF:
"Ranking often dominates regression in performance when dealing
with the high label noise typical of real-world social media data."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class RegressionHead(nn.Module):
    """
    Regression head for predicting continuous performance values.

    Use case: Analytical models, quantitative forecasting
    Example: y = log(engagement_rate)
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize regression head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict continuous value.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Predicted values [batch]
        """
        return self.head(x).squeeze(-1)


class RankingHead(nn.Module):
    """
    Ranking head for pairwise performance comparison.

    Use case: Identifying top-performing creatives from a set
    Example: P(y_i > y_j | V_i, V_j)

    More robust to label noise than regression.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize ranking head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute ranking score.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Ranking scores [batch]
        """
        return self.head(x).squeeze(-1)

    def compare(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute probability that video i outperforms video j.

        P(y_i > y_j) = sigmoid(score_i - score_j)

        Args:
            x_i: Features for video i [batch, input_dim]
            x_j: Features for video j [batch, input_dim]

        Returns:
            Probability [batch]
        """
        score_i = self.forward(x_i)
        score_j = self.forward(x_j)
        return torch.sigmoid(score_i - score_j)

    def compare_from_scores(
        self,
        score_i: torch.Tensor,
        score_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute comparison probability from pre-computed scores.

        Args:
            score_i: Ranking scores for video i [batch]
            score_j: Ranking scores for video j [batch]

        Returns:
            Probability [batch]
        """
        return torch.sigmoid(score_i - score_j)


class BucketingHead(nn.Module):
    """
    Bucketing head for classifying into performance tiers.

    Use case: Dashboards, non-technical user interfaces
    Example: y in {Low, Med, High, Viral}
    """

    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        num_buckets: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize bucketing head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_buckets: Number of performance tiers
            dropout: Dropout probability
        """
        super().__init__()

        self.num_buckets = num_buckets

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_buckets),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute bucket logits.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Bucket logits [batch, num_buckets]
        """
        return self.head(x)

    def predict_bucket(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict bucket index.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Predicted bucket indices [batch]
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get bucket probabilities.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Bucket probabilities [batch, num_buckets]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_bucket_name(self, bucket_idx: int) -> str:
        """Get human-readable bucket name."""
        if bucket_idx < len(self.BUCKET_NAMES):
            return self.BUCKET_NAMES[bucket_idx]
        return f"Bucket_{bucket_idx}"


class MultiTaskOutputHeads(nn.Module):
    """
    Combined multi-task output heads.

    Provides all three prediction types from a shared representation.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        num_buckets: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize multi-task heads.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension for each head
            num_buckets: Number of bucketing tiers
            dropout: Dropout probability
        """
        super().__init__()

        self.regression = RegressionHead(input_dim, hidden_dim, dropout)
        self.ranking = RankingHead(input_dim, hidden_dim, dropout)
        self.bucketing = BucketingHead(input_dim, hidden_dim, num_buckets, dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute all predictions.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Dictionary with:
                - regression: Continuous predictions [batch]
                - ranking_score: Ranking scores [batch]
                - bucket_logits: Bucket logits [batch, num_buckets]
        """
        return {
            "regression": self.regression(x),
            "ranking_score": self.ranking(x),
            "bucket_logits": self.bucketing(x),
        }

    def predict_all(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get all predictions with post-processing.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Dictionary with processed predictions
        """
        outputs = self.forward(x)

        return {
            "regression": outputs["regression"],
            "ranking_score": outputs["ranking_score"],
            "bucket_idx": torch.argmax(outputs["bucket_logits"], dim=-1),
            "bucket_probs": F.softmax(outputs["bucket_logits"], dim=-1),
        }
