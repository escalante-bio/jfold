"""Shared JAX building blocks for AF3-family structure prediction models."""

from jfold.inference import for_inference
from jfold.model import autocast

__all__ = ["autocast", "for_inference"]
