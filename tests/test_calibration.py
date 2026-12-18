import pytest
from scipy.stats import binom

from canarywatch.experiments.calibration import binomial_threshold, canary_batch_share


def test_binomial_threshold_meets_target_and_is_minimal():
    thr = binomial_threshold(20, 0.05, 0.001)
    assert binom.sf(thr - 1, 20, 0.05) <= 0.001  # target met
    assert binom.sf(thr - 2, 20, 0.05) > 0.001  # no smaller threshold would


def test_binomial_threshold_unreachable_raises():
    with pytest.raises(ValueError, match="no threshold"):
        binomial_threshold(2, 0.9, target_fpr=1e-12)


def test_canary_batch_share():
    # 200 canaries in 50k, batch 32: ~12% of batches carry >= 1 canary
    share = canary_batch_share(50_000, 200, 32)
    assert 0.10 < share < 0.14
    assert canary_batch_share(100, 100, 32) == 1.0
    assert canary_batch_share(1_000_000, 5, 32) < 0.001
