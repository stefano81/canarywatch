import json
import os

import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support

from canarywatch.config import RunConfig, get_outlier_percentage
from canarywatch.detection.common import compute_metrics, get_filtered_metric, get_metrics_from_config, plot_f1_chart
from canarywatch.paths import CACHE_PATH, DST_CSV_PATH
from canarywatch.reader import get_metric


def compute_zscore(d, configs: RunConfig, degs=3):
    if configs.detection.use_pca:
        pca = PCA(n_components=1)
        d = pd.DataFrame(d, index=range(len(d)))
        d = pca.fit_transform(d).squeeze()

    y_pred = zscore(d)
    y_pred = np.abs(y_pred) < degs
    return [0 if y else 1 for y in y_pred]


def compute_accuracy(configs: RunConfig):
    n = len(os.listdir("./prov/")) - 1
    file_path = f"./prov/run_{n:04d}/metrics.json"

    with open(file_path) as f:
        data = json.load(f)
    loss = get_metric(data, "Loss", sort_by="time")
    loss = (
        loss[loss["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else loss["value"]
    )

    gt = get_metric(data, "Outlier", sort_by="time")
    gt = (
        gt[gt["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else gt["value"]
    )
    gt = [any(g) for g in gt]

    LOF = compute_zscore(loss.values, configs)
    print("ZSCORE")
    print(pd.Series(LOF).value_counts())
    print(compute_metrics(gt, LOF))


def compute_bruteforce_accuracy(configs: RunConfig, create_chart=False, id_exp=None):
    window_sizes = np.arange(1.0, 3.0, 0.1)
    if id_exp is None:
        id_exp = len(os.listdir(f"{CACHE_PATH}/prov/")) - 1
    file_path = f"{CACHE_PATH}/prov/run_{id_exp:04d}/metrics.json"

    with open(file_path) as f:
        data = json.load(f)
    comb = get_metrics_from_config(configs, data)
    comb.columns = range(len(comb.columns))
    scaler = preprocessing.StandardScaler()
    comb = scaler.fit_transform(comb)
    comb = pd.DataFrame(comb, columns=range(comb.shape[1]))

    gt = get_filtered_metric(configs, data, "Outlier")
    gt = [1 if any(g) else 0 for g in gt]

    res = []
    for w in window_sizes:
        LOF = compute_zscore(comb.values, configs, degs=w)
        p, r, f, _ = precision_recall_fscore_support(gt, LOF, average="binary")
        res.append({"window_size": w, "precision": p, "recall": r, "f1_score": f})
    res = pd.DataFrame(res, index=window_sizes)

    dstfilename = f"ZSCORE_{configs.model.type}_{configs.dataset.type}_{get_outlier_percentage(configs)}"
    res.to_csv(f"{DST_CSV_PATH}/{dstfilename}.csv")

    if create_chart:
        plot_f1_chart(res, dstfilename)
