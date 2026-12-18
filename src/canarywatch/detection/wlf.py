import json
import os

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support

from canarywatch.config import RunConfig, get_outlier_percentage
from canarywatch.detection.common import compute_metrics, get_filtered_metric, get_metrics_from_config, plot_f1_chart
from canarywatch.paths import CACHE_PATH, DST_CSV_PATH
from canarywatch.reader import get_metric


def compute_wlf(d, configs: RunConfig, alpha=0.05):
    # alpha = determine_alpha(d)
    if configs.detection.use_pca:
        pca = PCA(n_components=2)
        d = pd.DataFrame(d, index=range(len(d)))
        d = pca.fit_transform(d).squeeze()

    outliers = pd.DataFrame(0, index=range(d.shape[0]), columns=range(d.shape[1]))
    for col in range(d.shape[1]):
        dc = d[:, col]
        mu, sigma = np.mean(dc), np.std(dc)
        likelihoods = stats.norm(mu, sigma).pdf(dc)
        threshold = np.percentile(likelihoods, alpha * 100)
        outliers[col] = (likelihoods < threshold).astype(int)
    return outliers.any(axis=1).astype(int)


def compute_accuracy(configs: RunConfig):
    n = len(os.listdir("./prov/")) - 1
    file_path = f"./prov/run_{n:04d}/metrics.json"

    with open(file_path) as f:
        data = json.load(f)
    loss = get_metric(data, "Loss", sort_by="time")
    # grad0 = get_metric(data, "Backward_time", sort_by="time")
    grad1 = get_metric(data, "Step_time", sort_by="time")
    grad2 = get_metric(data, "gpu_usage", sort_by="time")

    loss = (
        loss[loss["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else loss["value"]
    )
    grad1 = (
        grad1[grad1["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else grad1["value"]
    )
    grad2 = (
        grad2[grad2["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else grad2["value"]
    )

    comb = pd.concat([loss, grad1, grad2], axis=1)

    gt = get_metric(data, "Outlier", sort_by="time")
    gt = (
        gt[gt["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else gt["value"]
    )
    gt = [any(g) for g in gt]

    LOF = compute_wlf(comb.values, configs)
    print("WLF")
    print(pd.Series(LOF).value_counts())
    print(compute_metrics(gt, LOF))


def compute_bruteforce_accuracy(configs: RunConfig, create_chart=False, id_exp=None):
    window_sizes = np.arange(0.0, 1.0, 0.1)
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
        LOF = compute_wlf(comb.values, configs, alpha=w)
        p, r, f, _ = precision_recall_fscore_support(gt, LOF, average="binary")
        res.append({"window_size": w, "precision": p, "recall": r, "f1_score": f})

    res = pd.DataFrame(res, index=window_sizes)
    dstfilename = (
        f"WLF_{configs.model.type}_{configs.dataset.type}_"
        f"{get_outlier_percentage(configs)}_bs{configs.dataset.batch_size}"
    )
    res.to_csv(f"{DST_CSV_PATH}/{dstfilename}.csv")

    if create_chart:
        plot_f1_chart(res, dstfilename)
