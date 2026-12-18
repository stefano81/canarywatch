import yaml


def get_attr_or(o, a, e):
    if a not in o:
        print(f"Attribute {a} not found, defaulting to {e}")
        return e
    return o[a]


class ModelConfigs:
    def __init__(self, d):
        self.type = get_attr_or(d["model"], "type", "mlp")
        self.inner_size = get_attr_or(d["model"], "inner_size", 1280)
        self.model_path = get_attr_or(d["model"], "model_path", None)
        self.perturbate_embeddings = get_attr_or(d["model"], "perturbate_embeddings", False)


class DatasetConfigs:
    def __init__(self, d):
        self.type = get_attr_or(d["dataset"], "type", "samples")
        self.samples_per_class = get_attr_or(d["dataset"], "samples_per_class", 20000)
        self.classes = get_attr_or(d["dataset"], "classes", 2)
        self.shuffle = get_attr_or(d["dataset"], "shuffle", True)
        self.outlier_number = get_attr_or(d["dataset"], "outlier_number", 10)
        self.outlier_range = get_attr_or(d["dataset"], "outlier_range", 0.05)
        self.outlier_distance = get_attr_or(d["dataset"], "outlier_distance", 0.01)
        self.outlier_percentage = get_attr_or(d["dataset"], "outlier_percentage", None)
        self.outlier_mode = get_attr_or(d["dataset"], "outlier_mode", "invert")
        self.canary_count = get_attr_or(d["dataset"], "canary_count", 200)
        self.subpop_count = get_attr_or(d["dataset"], "subpop_count", 100)
        self.subpop_class = get_attr_or(d["dataset"], "subpop_class", 0)
        self.max_samples = get_attr_or(d["dataset"], "max_samples", None)
        self.batch_size = get_attr_or(d["dataset"], "batch_size", 32)
        self.context_len = get_attr_or(d["dataset"], "context_len", 500)


class RunHelpersConfig:
    def __init__(self, d):
        self.optimizer = get_attr_or(d["run"], "optimizer", "Adam")
        self.criterion = get_attr_or(d["run"], "criterion", "CrossEntropyLoss")
        self.epochs = get_attr_or(d["run"], "epochs", 3)
        self.learning_rate = get_attr_or(d["run"], "learning_rate", 1e-3)
        self.device = get_attr_or(d["run"], "device", "cuda")
        self.seed = get_attr_or(d["run"], "seed", 42)


class DetectionConfig:
    def __init__(self, d):
        self.keep_epochs = get_attr_or(d["detection"], "keep_epochs", [])
        self.use_pca = get_attr_or(d["detection"], "use_pca", False)
        self.techniques = get_attr_or(d["detection"], "techniques", [])
        self.window_size = get_attr_or(d["detection"], "window_size", 5)
        self.metrics = get_attr_or(d["detection"], "metrics", ["Loss"])


class IdentificationConfig:
    def __init__(self, d):
        self.window_size = get_attr_or(d["identification"], "window_size", 5)
        self.use_pca = get_attr_or(d["identification"], "use_pca", False)
        self.keep_epochs = get_attr_or(d["identification"], "keep_epochs", [])
        self.techniques = get_attr_or(d["identification"], "techniques", [])
        self.metrics = get_attr_or(d["identification"], "metrics", ["Loss"])


class ExperimentConfig:
    def __init__(self, d):
        self.name = get_attr_or(d["experiment"], "name", "experiment")
        self.seeds = get_attr_or(d["experiment"], "seeds", [42])
        # injection seed is independent of the training seed so that cohorts
        # are identical across seeds (E6 requirement)
        self.injection_seed = get_attr_or(d["experiment"], "injection_seed", 1337)
        self.fpr_targets = get_attr_or(d["experiment"], "fpr_targets", [0.001, 0.01])
        self.shadow_count = get_attr_or(d["experiment"], "shadow_count", 32)
        self.shadow_fraction = get_attr_or(d["experiment"], "shadow_fraction", 0.5)
        self.naive_cohort_k = get_attr_or(d["experiment"], "naive_cohort_k", None)
        self.correlation_threshold = get_attr_or(d["experiment"], "correlation_threshold", 0.3)
        self.eval_batch_size = get_attr_or(d["experiment"], "eval_batch_size", 512)
        # identification threshold: None -> epochs//3 fallback, or the
        # value computed by the calibrate stage (calibration_*.json)
        self.flag_thr = get_attr_or(d["experiment"], "flag_thr", None)
        self.calibration_alphas = get_attr_or(d["experiment"], "calibration_alphas", [0.01, 0.02, 0.05, 0.1])
        self.calibration_target_fpr = get_attr_or(d["experiment"], "calibration_target_fpr", 0.001)


class RunConfig:
    def __init__(self, path):

        with open(path) as file:
            d = yaml.safe_load(file)

        # every section is optional: missing sections fall back to defaults
        for section in ("model", "dataset", "run", "detection", "identification", "experiment"):
            d.setdefault(section, {})

        self.model = ModelConfigs(d)
        self.dataset = DatasetConfigs(d)
        self.run = RunHelpersConfig(d)
        self.detection = DetectionConfig(d)
        self.identification = IdentificationConfig(d)
        self.experiment = ExperimentConfig(d)


def get_outlier_percentage(configs: RunConfig):
    """Outlier ratio as a fraction of the dataset. Uses the explicit
    outlier_percentage setting when available, otherwise derives it from
    outlier_number and the dataset size."""
    if configs.dataset.outlier_percentage is not None:
        return configs.dataset.outlier_percentage
    n_samples = configs.dataset.samples_per_class * configs.dataset.classes
    return configs.dataset.outlier_number / n_samples
