"""CanaryWatch: training-time detection of membership-inference-vulnerable
samples.

Watches batch-level runtime signals -- loss, gradient norms, timing --
recorded as structured run logs during ordinary training, and flags the
samples that behave like canaries: rare, memorization-prone training
points that leak membership information.
"""

__version__ = "0.1.0"
