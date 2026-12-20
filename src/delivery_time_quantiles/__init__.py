"""Calibrated quantile forecasts for last-mile delivery time."""

from .evaluate import (
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    pinball_loss,
)
from .features import FeatureBuilder, haversine_km
from .models import QuantileDeliveryModel
from .schema import validate
from .synthetic import generate_synthetic

__version__ = "0.1.0"
__all__ = [
    "FeatureBuilder",
    "QuantileDeliveryModel",
    "coverage",
    "coverage_width_curve",
    "evaluate",
    "evaluate_by_segment",
    "generate_synthetic",
    "haversine_km",
    "pinball_loss",
    "validate",
]
