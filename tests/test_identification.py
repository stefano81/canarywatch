import pandas as pd

from canarywatch.identification.common import get_sample_ground_truth


def test_get_sample_ground_truth():
    # sample 1 is flagged as an outlier in both batches that contain it
    indices = pd.DataFrame({"value": [[0, 1, 2], [3, 1, 4]]})
    outliers = [[False, True, False], [False, True, False]]
    assert get_sample_ground_truth(indices, outliers) == [0, 1, 0, 0, 0]


def test_get_sample_ground_truth_infers_size_from_largest_index():
    indices = pd.DataFrame({"value": [[5, 6]]})
    outliers = [[True, False]]
    assert get_sample_ground_truth(indices, outliers) == [0, 0, 0, 0, 0, 1, 0]
