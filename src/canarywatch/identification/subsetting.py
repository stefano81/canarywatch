import json
import os

import pandas as pd
from sklearn import preprocessing
from sklearn.metrics import precision_recall_fscore_support

from canarywatch.config import RunConfig
from canarywatch.detection.lof import compute_LOF
from canarywatch.detection.mahalanobis import compute_mahalanobis
from canarywatch.detection.wlf import compute_wlf
from canarywatch.identification.common import (
    get_epochs,
    get_filtered_metric,
    get_filtered_metric_full,
    get_metrics_from_config,
    get_sample_ground_truth,
)
from canarywatch.paths import CACHE_PATH

# Identification-stage detector settings. Fixed values inherited from the
# original experiments; principled calibration on clean runs is planned.
WLF_ALPHA = 0.8
MAHA_CONFIDENCE = 0.2
LOF_CONTAMINATION = 0.4


def multi_list_intersection(batches_of_indices):
    bf = set(batches_of_indices[0])
    for i in range(1, len(batches_of_indices)):
        bf = bf.intersection(set(batches_of_indices[i]))
    return list(bf)


def get_common_outliers(configs: RunConfig, id_exp=None):
    if id_exp is None:
        id_exp = len(os.listdir(f"{CACHE_PATH}/prov/")) - 1

    file_path = f"{CACHE_PATH}/prov/run_{id_exp:04d}/metrics.json"

    with open(file_path) as f:
        data = json.load(f)
    comb = get_metrics_from_config(configs, data)
    cols = range(len(comb.columns))
    comb.columns = cols
    scaler = preprocessing.StandardScaler()
    comb = scaler.fit_transform(comb)
    comb = pd.DataFrame(comb, columns=cols)

    outlier_values = get_filtered_metric(configs, data, "Outlier").to_numpy()
    indices = get_filtered_metric_full(configs, data, "Indices").reset_index()
    sample_gt = get_sample_ground_truth(indices, outlier_values)

    print("WLF FOR SUBSETTING")
    outliers = compute_wlf(comb.values, configs, alpha=WLF_ALPHA)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)

    print("MAHA FOR SUBSETTING")
    outliers = compute_mahalanobis(comb.values, configs, confidence=MAHA_CONFIDENCE)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)

    print("LOF FOR SUBSETTING")
    outliers, _ = compute_LOF(comb.values, configs, contamination=LOF_CONTAMINATION)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)


def calculate_value_counting(configs: RunConfig, outliers_pred, indices, sample_gt):
    # one independent list per epoch: [[]] * n would alias the same list and
    # turn the cross-epoch intersection into a union
    possible_indices = [[] for _ in get_epochs(configs)]
    for i, e in enumerate(get_epochs(configs)):
        outliers_e = outliers_pred[indices["epoch"] == e]
        indices_e = indices[indices["epoch"] == e]
        for o in range(len(outliers_e)):
            if outliers_e.iloc[o] == 1:
                possible_indices[i] += indices_e["value"].iloc[o]

    possible_indices = multi_list_intersection(possible_indices)
    pred = [1 if i in possible_indices else 0 for i in range(len(sample_gt))]

    print("SAMPLE-LEVEL P/R/F1:\t", precision_recall_fscore_support(sample_gt, pred, average="binary", zero_division=0))
