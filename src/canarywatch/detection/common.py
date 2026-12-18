import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score

from canarywatch.config import RunConfig
from canarywatch.paths import DST_IMG_PATH
from canarywatch.reader import get_metric


def get_metrics_from_config(configs: RunConfig, data):
    total = []
    for metric in configs.detection.metrics:
        m = get_filtered_metric(configs, data, metric)
        total.append(m)
    if len(total) == 1:
        total.append(pd.Series([0.0] * len(total[0])))
    return pd.concat(total, axis=1)


def get_filtered_metric(configs: RunConfig, data, metric):
    m = get_metric(data, f"{metric}", sort_by="time")
    m = (
        m[m["epoch"].isin(configs.detection.keep_epochs)]["value"]
        if configs.detection.keep_epochs != []
        else m["value"]
    )
    return m


def get_filtered_metric_full(configs: RunConfig, data, metric):
    m = get_metric(data, f"{metric}", sort_by="time")
    m = m[m["epoch"].isin(configs.detection.keep_epochs)] if configs.detection.keep_epochs != [] else m
    return m


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return pd.DataFrame(
        {"accuracy": accuracy_score(y_true, y_pred), "f1_score": f1_score(y_true, y_pred)}, index=[0]
    ).T.round(3)


def plot_f1_chart(res, dstfilename):
    sns.lineplot(res, x="window_size", y="precision", color="tab:blue", label="precision")
    sns.lineplot(res, x="window_size", y="recall", color="tab:orange", label="recall")
    sns.lineplot(res, x="window_size", y="f1_score", color="tab:green", label="f1_score")
    plt.ylabel("")
    plt.legend()
    os.makedirs(DST_IMG_PATH, exist_ok=True)
    plt.savefig(f"{DST_IMG_PATH}/{dstfilename}.png")
    plt.clf()
