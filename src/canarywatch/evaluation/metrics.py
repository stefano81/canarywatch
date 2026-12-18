import os

from canarywatch.config import RunConfig
from canarywatch.detection import (
    dbscan,
    expma,
    ham,
    lof,
    mahalanobis,
    multi_ham,
    wlf,
    zscore,
)
from canarywatch.identification import subsetting, value_counting
from canarywatch.paths import DST_CSV_PATH


def match_detection_tech(tech):
    match tech:
        case "ham":
            return ham
        case "lof":
            return lof
        case "zscore":
            return zscore
        case "expma":
            return expma
        case "maha":
            return mahalanobis
        case "multi_ham":
            return multi_ham
        case "dbscan":
            return dbscan
        case "wlf":
            return wlf
        case _:
            raise AttributeError(f">match_detection_tech({tech}) is not available")


def match_identification_tech(tech):
    match tech:
        case "value_counting":
            return value_counting
        case "subsetting":
            return subsetting
        case _:
            raise AttributeError(f">match_identification_tech({tech}) is not available")


def calculate_metrics(configs: RunConfig, id_exp=None):
    os.makedirs(DST_CSV_PATH, exist_ok=True)

    for tech in configs.detection.techniques:
        match_detection_tech(tech).compute_bruteforce_accuracy(configs, create_chart=True, id_exp=id_exp)

    for tech in configs.identification.techniques:
        match_identification_tech(tech).get_common_outliers(configs, id_exp=id_exp)
