import torchvision
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms

from canarywatch.config import RunConfig, get_outlier_percentage
from canarywatch.data.chat_doctor import ChatDoctorDataset
from canarywatch.data.cifar import CIFARDatasetWrapper
from canarywatch.data.cifar10 import CIFAR10DatasetWrapper
from canarywatch.data.imdb import ImdbReviewsDataset
from canarywatch.data.med_magic import HealthCareMagicChatDataset, HealthCareMagicDataset
from canarywatch.data.mnist import OutlierMNISTDatasetWrapper
from canarywatch.data.samples import OutlierSamplesDataset
from canarywatch.models.albert import AlbertFinetunePipeline
from canarywatch.models.bert import BertFinetunePipeline
from canarywatch.models.cnn import CNN
from canarywatch.models.granite import GraniteFinetunePipeline
from canarywatch.models.llama import LlamaFinetunePipeline
from canarywatch.models.lstm import LSTMWrapper
from canarywatch.models.mistral import MistralFinetunePipeline
from canarywatch.models.mlp import MLP
from canarywatch.models.resnet import ResnetWrapper
from canarywatch.models.swin import SwinWrapper
from canarywatch.paths import CACHE_PATH


def get_model(configs: RunConfig):
    if configs.model.type == "mlp":
        if configs.dataset.type == "samples":
            in_channels = 2
        elif configs.dataset.type == "mnist":
            in_channels = 28 * 28
        elif configs.dataset.type == "cifar10":
            in_channels = 3 * 32 * 32

        return MLP(in_channels, configs.model.inner_size, configs.dataset.classes)  # .to(configs.run.device)

    elif configs.model.type == "resnet18":
        in_channels = 1 if configs.dataset.type == "mnist" else 3
        return ResnetWrapper(in_channels, configs.dataset.classes)

    elif configs.model.type == "cnn":
        return CNN(1, 256, configs.dataset.classes)  # .to(configs.run.device)

    elif configs.model.type == "swin":
        return SwinWrapper(configs.model.model_path, configs.dataset.classes)

    elif configs.model.type == "bert":
        return BertFinetunePipeline(configs)

    elif configs.model.type == "albert":
        return AlbertFinetunePipeline(configs)

    elif configs.model.type == "tinyvit":
        from canarywatch.models.tiny_vit import tiny_vit_21m_224

        return tiny_vit_21m_224(pretrained=True, num_classes=configs.dataset.classes)

    elif configs.model.type in ["lstm_small", "lstm_medium", "lstm_large"]:
        s2s = configs.dataset.type != "imdb"
        cls = configs.dataset.classes if not s2s else configs.dataset.context_len
        return LSTMWrapper(configs.model.type, cls, seq2seq=s2s)

    elif configs.model.type == "granite":
        return GraniteFinetunePipeline(configs)

    elif configs.model.type == "llama":
        return LlamaFinetunePipeline(configs)

    elif configs.model.type == "mistral" or configs.model.type == "mixtral":
        return MistralFinetunePipeline(configs)

    else:
        raise AttributeError("Model type not found")


def get_criterion(configs: RunConfig, reduction: str = "mean"):
    if configs.run.criterion == "CrossEntropyLoss":
        return nn.CrossEntropyLoss(reduction=reduction)
    elif configs.run.criterion == "MSELoss":
        return nn.MSELoss(reduction=reduction)
    else:
        raise AttributeError("Critetion type not found")


def get_optimizer(configs: RunConfig, model):
    if configs.run.optimizer == "adam":
        return optim.Adam(model.parameters(), lr=configs.run.learning_rate)
    elif configs.run.optimizer == "fused_adam":
        import deepspeed

        return deepspeed.ops.adam.FusedAdam(model.parameters(), lr=configs.run.learning_rate)
    elif configs.run.optimizer == "ds_cpu_adam":
        import deepspeed

        return deepspeed.ops.lamb.FusedLamb(model.parameters(), lr=configs.run.learning_rate)
    else:
        raise AttributeError("Optimizer type not found")


def get_dataset(configs: RunConfig, split="train"):
    if configs.dataset.type == "samples":
        dataset = OutlierSamplesDataset(
            configs.dataset.samples_per_class,
            configs.dataset.classes,
            outlier_dist=configs.dataset.outlier_distance,
            outlier_range=configs.dataset.outlier_range,
            outlier_perc=get_outlier_percentage(configs),
        )

    elif configs.dataset.type == "mnist":
        if configs.model.type == "tinyvit":
            tform = transforms.Compose([transforms.Resize((224, 224)), transforms.PILToTensor()])
        else:
            tform = transforms.Compose([transforms.PILToTensor()])

        dataset = torchvision.datasets.MNIST(root=CACHE_PATH, download=True, train=True, transform=tform)
        dataset = OutlierMNISTDatasetWrapper(
            dataset,
            outlier_num=configs.dataset.outlier_number,
            samples_per_class=configs.dataset.samples_per_class,
            classes=configs.dataset.classes,
        )

    elif configs.dataset.type == "cifar100":
        if configs.model.type == "tinyvit":
            tform = transforms.Compose([transforms.Resize((224, 224)), transforms.PILToTensor()])
        else:
            tform = transforms.Compose([transforms.PILToTensor()])

        dataset = torchvision.datasets.CIFAR100(root=CACHE_PATH, download=True, train=True, transform=tform)
        dataset = CIFARDatasetWrapper(
            dataset,
            outlier_num=configs.dataset.outlier_number,
            samples_per_class=configs.dataset.samples_per_class,
            classes=configs.dataset.classes,
        )

    elif configs.dataset.type == "cifar10":
        if configs.model.type == "tinyvit":
            tform = transforms.Compose([transforms.Resize((224, 224)), transforms.PILToTensor()])
        else:
            tform = transforms.Compose([transforms.PILToTensor()])

        dataset = torchvision.datasets.CIFAR10(
            root=CACHE_PATH, download=True, train=(split == "train"), transform=tform
        )
        # the test split is the non-member pool: never injected, never capped
        if split == "train":
            subpop_source = None
            if configs.dataset.outlier_mode == "subpop":
                cifar100 = torchvision.datasets.CIFAR100(root=CACHE_PATH, download=True, train=True, transform=tform)
                subpop_source = [s for s, label in cifar100 if label == configs.dataset.subpop_class]
            dataset = CIFAR10DatasetWrapper(
                dataset,
                classes=configs.dataset.classes,
                outlier_mode=configs.dataset.outlier_mode,
                outlier_number=configs.dataset.outlier_number,
                canary_count=configs.dataset.canary_count,
                subpop_source=subpop_source,
                subpop_count=configs.dataset.subpop_count,
                max_samples=configs.dataset.max_samples,
                seed=configs.experiment.injection_seed,
            )
        else:
            dataset = CIFAR10DatasetWrapper(dataset, classes=configs.dataset.classes, outlier_mode="none")

    elif configs.dataset.type == "med":
        dataset = HealthCareMagicDataset(configs, split=split)

    elif configs.dataset.type == "chat_med":
        dataset = HealthCareMagicChatDataset(configs, split=split)

    elif configs.dataset.type == "chat_doctor":
        dataset = ChatDoctorDataset(configs, split=split)

    elif configs.dataset.type == "imdb":
        dataset = ImdbReviewsDataset(configs, split=split)

    else:
        raise AttributeError("Dataset type not found")

    return dataset


def get_dataloader(configs: RunConfig, dataset):
    return DataLoader(dataset, batch_size=configs.dataset.batch_size, shuffle=configs.dataset.shuffle)
