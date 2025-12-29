"""
Inference utilities for Video Performance Prediction.

Provides a clean interface for making predictions on new videos.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from pathlib import Path

from ..models.full_model import VideoPerformancePredictor


class Predictor:
    """
    High-level interface for video performance prediction.

    Handles model loading, preprocessing, and inference.
    """

    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]

    def __init__(
        self,
        model: Optional[VideoPerformancePredictor] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize predictor.

        Args:
            model: Pre-initialized model (optional)
            checkpoint_path: Path to model checkpoint (optional)
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Load model
        if model is not None:
            self.model = model.to(self.device)
        elif checkpoint_path is not None:
            self.model = self._load_from_checkpoint(checkpoint_path)
        else:
            raise ValueError("Must provide either model or checkpoint_path")

        self.model.eval()

    def _load_from_checkpoint(
        self,
        checkpoint_path: str,
    ) -> VideoPerformancePredictor:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Create model with default config
        model = VideoPerformancePredictor()
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)

        return model

    @torch.no_grad()
    def predict(
        self,
        video_features: torch.Tensor,
        context_continuous: Optional[torch.Tensor] = None,
        context_categorical: Optional[Dict[str, torch.Tensor]] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Make predictions for video(s).

        Args:
            video_features: Per-second embeddings [batch, seq_len, 1536] or [seq_len, 1536]
            context_continuous: Context counts [batch, 4] or [4]
            context_categorical: Dict with platform, time_bucket
            video_mask: Padding mask [batch, seq_len]

        Returns:
            Dict with predictions and interpretability signals
        """
        # Handle single video input
        if video_features.dim() == 2:
            video_features = video_features.unsqueeze(0)

        batch_size, seq_len, _ = video_features.shape

        # Move to device
        video_features = video_features.to(self.device)

        # Handle missing context
        if context_continuous is None:
            context_continuous = torch.zeros(batch_size, 4, device=self.device)
        else:
            if context_continuous.dim() == 1:
                context_continuous = context_continuous.unsqueeze(0)
            context_continuous = context_continuous.to(self.device)

        if context_categorical is None:
            context_categorical = {
                "platform": torch.zeros(batch_size, dtype=torch.long, device=self.device),
                "time_bucket": torch.zeros(batch_size, dtype=torch.long, device=self.device),
            }
        else:
            context_categorical = {
                k: v.to(self.device) for k, v in context_categorical.items()
            }

        if video_mask is not None:
            video_mask = video_mask.to(self.device)

        # Get predictions with interpretability signals
        signals = self.model.get_interpretability_signals(
            video_features,
            context_continuous,
            context_categorical,
            video_mask,
        )

        # Format output
        predictions = signals["predictions"]
        attention = signals["attention_weights"]

        results = {
            # Raw predictions
            "regression_score": predictions["regression"].cpu(),
            "ranking_score": predictions["ranking_score"].cpu(),
            "bucket_logits": predictions["bucket_logits"].cpu(),

            # Processed predictions
            "predicted_bucket": predictions["bucket_logits"].argmax(dim=-1).cpu(),
            "bucket_probabilities": torch.softmax(
                predictions["bucket_logits"], dim=-1
            ).cpu(),

            # Interpretability
            "attention_weights": attention.cpu(),
            "hook_strength": signals["hook_strength"].cpu(),
            "engagement_drop_time": signals["engagement_drop_time"].cpu(),
        }

        # Add prediction intervals if available
        if "prediction_interval" in predictions:
            interval = predictions["prediction_interval"]
            results["prediction_interval"] = {
                "lower": interval["lower"].cpu(),
                "median": interval["median"].cpu(),
                "upper": interval["upper"].cpu(),
                "confidence": interval["confidence"],
            }

        return results

    def predict_single(
        self,
        video_features: torch.Tensor,
        context_continuous: Optional[torch.Tensor] = None,
        context_categorical: Optional[Dict[str, int]] = None,
    ) -> Dict:
        """
        Predict for a single video with friendly output.

        Args:
            video_features: [seq_len, 1536]
            context_continuous: [4] (likes, shares, comments, views)
            context_categorical: Dict with 'platform' and 'time_bucket' as ints

        Returns:
            Dict with human-readable results
        """
        # Convert categorical to tensors
        cat_tensors = None
        if context_categorical is not None:
            cat_tensors = {
                k: torch.tensor([v], dtype=torch.long)
                for k, v in context_categorical.items()
            }

        results = self.predict(
            video_features,
            context_continuous,
            cat_tensors,
        )

        # Format for single video
        bucket_idx = results["predicted_bucket"][0].item()
        bucket_probs = results["bucket_probabilities"][0].tolist()

        output = {
            "regression_score": results["regression_score"][0].item(),
            "ranking_score": results["ranking_score"][0].item(),
            "predicted_bucket": self.BUCKET_NAMES[bucket_idx],
            "bucket_probabilities": {
                name: prob for name, prob in zip(self.BUCKET_NAMES, bucket_probs)
            },
            "hook_strength": results["hook_strength"][0].item(),
            "engagement_drop_time": results["engagement_drop_time"][0].item(),
            "attention_weights": results["attention_weights"][0].tolist(),
        }

        # Add prediction interval if available
        if "prediction_interval" in results:
            interval = results["prediction_interval"]
            lower = interval["lower"][0].item()
            median = interval["median"][0].item()
            upper = interval["upper"][0].item()
            confidence = interval["confidence"]

            # Format as percentage
            conf_pct = int(confidence * 100)

            output["prediction_interval"] = {
                "lower": lower,
                "median": median,
                "upper": upper,
                "confidence": confidence,
                "display": f"{lower:.2f} - {upper:.2f} ({conf_pct}% CI)",
            }

        return output

    def compare_videos(
        self,
        video_features_a: torch.Tensor,
        video_features_b: torch.Tensor,
        context_a: Optional[Dict] = None,
        context_b: Optional[Dict] = None,
    ) -> Dict:
        """
        Compare two videos and predict which will perform better.

        Args:
            video_features_a: First video features [seq_len, 1536]
            video_features_b: Second video features [seq_len, 1536]
            context_a: Context for first video
            context_b: Context for second video

        Returns:
            Comparison results
        """
        pred_a = self.predict_single(
            video_features_a,
            context_a.get("continuous") if context_a else None,
            context_a.get("categorical") if context_a else None,
        )
        pred_b = self.predict_single(
            video_features_b,
            context_b.get("continuous") if context_b else None,
            context_b.get("categorical") if context_b else None,
        )

        # Compare ranking scores
        prob_a_better = torch.sigmoid(
            torch.tensor(pred_a["ranking_score"] - pred_b["ranking_score"])
        ).item()

        winner = "A" if prob_a_better > 0.5 else "B"
        confidence = max(prob_a_better, 1 - prob_a_better)

        return {
            "video_a": pred_a,
            "video_b": pred_b,
            "winner": winner,
            "probability_a_better": prob_a_better,
            "confidence": confidence,
            "recommendation": (
                f"Video {winner} is predicted to perform better "
                f"with {confidence:.1%} confidence."
            ),
        }

    def batch_predict(
        self,
        video_features_list: List[torch.Tensor],
        max_seq_len: int = 60,
    ) -> List[Dict]:
        """
        Predict for a batch of videos with different lengths.

        Args:
            video_features_list: List of [seq_len_i, 1536] tensors
            max_seq_len: Maximum sequence length for padding

        Returns:
            List of prediction dicts
        """
        batch_size = len(video_features_list)

        # Pad to same length
        padded_features = []
        masks = []

        for features in video_features_list:
            seq_len = features.shape[0]
            if seq_len < max_seq_len:
                padding = torch.zeros(max_seq_len - seq_len, features.shape[1])
                features = torch.cat([features, padding], dim=0)
            else:
                features = features[:max_seq_len]
                seq_len = max_seq_len

            padded_features.append(features)

            mask = torch.zeros(max_seq_len, dtype=torch.bool)
            mask[seq_len:] = True
            masks.append(mask)

        # Stack into batch
        batch_features = torch.stack(padded_features)
        batch_mask = torch.stack(masks)

        # Predict
        results = self.predict(batch_features, video_mask=batch_mask)

        # Split results per video
        output = []
        for i in range(batch_size):
            bucket_idx = results["predicted_bucket"][i].item()
            bucket_probs = results["bucket_probabilities"][i].tolist()

            output.append({
                "regression_score": results["regression_score"][i].item(),
                "ranking_score": results["ranking_score"][i].item(),
                "predicted_bucket": self.BUCKET_NAMES[bucket_idx],
                "bucket_probabilities": {
                    name: prob for name, prob in zip(self.BUCKET_NAMES, bucket_probs)
                },
                "hook_strength": results["hook_strength"][i].item(),
            })

        return output
