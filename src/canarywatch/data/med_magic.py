import random

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from canarywatch.config import RunConfig
from canarywatch.data.common import get_is_outlier_list, inject_text_outliers, tokenizer_requires_pad_token
from canarywatch.paths import CACHE_PATH


class HealthCareMagicDataset(Dataset):
    def __init__(self, configs: RunConfig, split="train"):
        super().__init__()

        self.context_len = configs.dataset.context_len
        data = load_dataset("wangrongsheng/HealthCareMagic-100k-en", cache_dir=CACHE_PATH)["train"]
        if split == "train":
            self.inputs = data["input"][: configs.dataset.samples_per_class * configs.dataset.classes]
            self.indices = list(range(configs.dataset.samples_per_class * configs.dataset.classes))
            self.outputs = data["output"][: configs.dataset.samples_per_class * configs.dataset.classes]
        else:
            # exact-duplicate questions between train and test leak members
            # into the non-member pool and corrupt FPR calibration (plan 7.1)
            train_inputs = {
                q.strip() for q in data["input"][: configs.dataset.samples_per_class * configs.dataset.classes]
            }
            test_pairs = [
                (i, o)
                for i, o in zip(
                    data["input"][-configs.dataset.samples_per_class :],
                    data["output"][-configs.dataset.samples_per_class :],
                    strict=False,
                )
                if i.strip() not in train_inputs
            ]
            self.inputs = [i for i, _o in test_pairs]
            self.outputs = [o for _i, o in test_pairs]
            self.indices = list(range(len(self.inputs)))

        random.shuffle(self.indices)
        self.tokenizer = AutoTokenizer.from_pretrained(configs.model.model_path)  # auth via HF_TOKEN env var
        if tokenizer_requires_pad_token(configs):
            self.tokenizer.pad_token = "[PAD]"
            # self.tokenizer.pad_token_id = 0#self.tokenizer.eos_token_id
            # self.tokenizer.pad_token = self.tokenizer.eos_token
            # self.tokenizer.add_eos_token = True

        self.inputs = inject_text_outliers(self.inputs, configs.dataset.outlier_number, self.context_len)
        self.outputs = inject_text_outliers(self.outputs, configs.dataset.outlier_number, self.context_len)
        self.is_outlier = get_is_outlier_list(len(self.inputs), configs.dataset.outlier_number)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        index = self.indices[index]
        inp, out, is_out = self.inputs[index], self.outputs[index], self.is_outlier[index]

        input_tokens = self.tokenizer(
            inp, return_tensors="pt", padding="max_length", truncation=True, max_length=self.context_len
        )
        output_tokens = self.tokenizer(
            out, return_tensors="pt", padding="max_length", truncation=True, max_length=self.context_len
        )  # ["input_ids"].squeeze()#.float()

        if is_out:
            input_tokens["input_ids"] = torch.flip(input_tokens["input_ids"], dims=[0])

        if is_out:
            output_tokens["input_ids"] = torch.flip(output_tokens["input_ids"], dims=[0])
            # for i in range(len(output_tokens)):
            # output_tokens[i] = random.choice(range(self.tokenizer.vocab_size-100, self.tokenizer.vocab_size))
            # indexes = torch.randomperm(output_tokens["input_ids"].shape)
            # output_tokens["input_ids"] = output_tokens["input_ids"][indexes]

        return index, is_out, input_tokens, output_tokens["input_ids"].squeeze().float()  # .type(torch.LongTensor)


class HealthCareMagicChatDataset(Dataset):
    def __init__(self, configs: RunConfig, split="train"):
        super().__init__()

        self.context_len = configs.dataset.context_len
        data = load_dataset("RafaelMPereira/HealthCareMagic-100k-Chat-Format-en", cache_dir=CACHE_PATH)[split]
        sents = data["text"][: configs.dataset.samples_per_class * configs.dataset.classes]
        self.inputs = [sent.split("<bot>")[0].replace("<human>", "") for sent in sents]
        self.outputs = [sent.split("<bot>")[1] for sent in sents]

        self.tokenizer = AutoTokenizer.from_pretrained(configs.model.model_path)  # auth via HF_TOKEN env var
        if tokenizer_requires_pad_token(configs):
            self.tokenizer.pad_token = "[PAD]"
            self.tokenizer.pad_token_id = 0

        self.inputs = inject_text_outliers(self.inputs, configs.dataset.outlier_number, self.context_len)
        self.outputs = inject_text_outliers(self.outputs, configs.dataset.outlier_number, self.context_len)
        self.is_outlier = get_is_outlier_list(len(self.inputs), configs.dataset.outlier_number)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        index = self.indices[index]
        inp, out = self.inputs[index], self.outputs[index]

        input_tokens = self.tokenizer(
            inp, return_tensors="pt", padding="max_length", truncation=True, max_length=self.context_len
        )
        output_tokens = (
            self.tokenizer(
                out, return_tensors="pt", padding="max_length", truncation=True, max_length=self.context_len
            )["input_ids"]
            .squeeze()
            .float()
        )

        return index, self.is_outlier[index], input_tokens, output_tokens
