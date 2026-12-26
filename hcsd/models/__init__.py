"""Separate machine-learning models for the HCSD research tasks.

Model A: real-time typing error classification (synthetic pipeline validation).
Model B: post-interruption degradation regression.
Model C: interruption impact classification.
Model D: recovery survival analysis.
Model E: anomaly detection.

Each model has an explicit artifact contract in :mod:`hcsd.models.registry`.
"""
