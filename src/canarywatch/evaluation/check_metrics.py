import argparse
import json
import os

import matplotlib.pyplot as plt
from dotenv import load_dotenv

from canarywatch.config import RunConfig
from canarywatch.evaluation.metrics import calculate_metrics
from canarywatch.identification.common import get_filtered_metric
from canarywatch.paths import CACHE_PATH, DST_IMG_PATH


def main(configs: RunConfig, id_exp: int | None = None):

    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["HF_DATASETS_CACHE"] = CACHE_PATH
    os.environ["TRANSFORMERS_CACHE"] = CACHE_PATH

    if id_exp is None:
        id_exp = len(os.listdir(f"{CACHE_PATH}/prov/")) - 1

    old = configs.identification.keep_epochs
    file_path = f"{CACHE_PATH}/prov/run_{id_exp:04d}/metrics.json"
    with open(file_path) as f:
        data = json.load(f)
    configs.identification.keep_epochs = []
    gt = get_filtered_metric(configs, data, "Loss")
    outs = [any(v) for v in get_filtered_metric(configs, data, "Outlier").tolist()]
    plt.plot(gt)
    for i in range(len(outs)):
        if outs[i]:
            plt.axvline(i, color="red", linestyle="dashed", alpha=0.7, linewidth=1)

    os.makedirs(DST_IMG_PATH, exist_ok=True)
    plt.savefig(f"{DST_IMG_PATH}/loss_{id_exp}.png")
    plt.clf()

    configs.identification.keep_epochs = old
    calculate_metrics(configs, id_exp)


def cli():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf")
    parser.add_argument("-i", "--id", type=int, default=None)
    args = parser.parse_args()

    configs = RunConfig(args.conf)
    main(configs, args.id)


if __name__ == "__main__":
    cli()
