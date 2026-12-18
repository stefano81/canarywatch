import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from canarywatch.config import RunConfig, get_outlier_percentage
from canarywatch.detection.common import get_filtered_metric, get_metrics_from_config
from canarywatch.detection.lof import compute_LOF
from canarywatch.detection.mahalanobis import compute_mahalanobis
from canarywatch.detection.wlf import compute_wlf
from canarywatch.detection.zscore import compute_zscore
from canarywatch.paths import CACHE_PATH


def compute_accuracy(configs: RunConfig, OUTLIER_FP_RATIO):
    n = len(os.listdir(f"{CACHE_PATH}/prov/")) - 1
    file_path = f"{CACHE_PATH}/prov/IBM_outliers_{n}/provgraph_IBM_outliers.json"

    with open(file_path) as f:
        data = json.load(f)
    comb = get_metrics_from_config(configs, data)

    gt = get_filtered_metric(configs, data, "Outlier")
    gt = [1 if any(g) else 0 for g in gt]

    MAHA = compute_mahalanobis(comb.values, configs, confidence=0.1)
    LOF, _ = compute_LOF(comb.values, configs, contamination=0.4)
    WLF = compute_wlf(comb.values, configs, alpha=0.8)
    ZSCORE = compute_zscore(comb.values, configs, degs=1)

    voting = np.array(MAHA) + np.array(LOF) + np.array(WLF) + np.array(ZSCORE)

    num_to_keep = int(
        get_outlier_percentage(configs) * configs.dataset.samples_per_class * configs.dataset.classes * OUTLIER_FP_RATIO
    )
    # highest vote sums mark the most outlier-like batches: sort descending
    voting = pd.Series(voting).sort_values(ascending=False).head(num_to_keep).index.to_list()
    pred = [1 if i in voting else 0 for i in range(len(gt))]

    print("VOTING")
    print(pd.Series(pred).value_counts())
    print(precision_recall_fscore_support(gt, pred, average="binary"))
