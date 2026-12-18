import argparse
import os
import time

import torch
from dotenv import load_dotenv
from tqdm import tqdm

from canarywatch import recording
from canarywatch.config import RunConfig
from canarywatch.evaluation.metrics import calculate_metrics
from canarywatch.getters import get_criterion, get_dataloader, get_dataset, get_model, get_optimizer
from canarywatch.paths import CACHE_PATH
from canarywatch.training.checkpoint import load_checkpoint, save_checkpoint
from canarywatch.training.gradient import compute_gradient_norm_per_layer
from canarywatch.training.seed import set_seed


def train_model(configs: RunConfig, model, criterion, optimizer, train_loader, start_epoch=0, checkpoint_path=None):
    criterion_ps = get_criterion(configs, reduction="none")
    model.train()
    for e in range(start_epoch, configs.run.epochs):
        for indices, is_outlier, X_batch, y_batch in tqdm(train_loader):
            step_time = time.time()
            optimizer.zero_grad()

            X_batch, y_batch = X_batch.to(configs.run.device), y_batch.to(configs.run.device)

            outputs = model(X_batch)
            if isinstance(outputs, tuple):
                outputs = outputs[0]  # most models return (logits, None)

            loss = criterion(outputs, y_batch)

            try:
                sample_loss = criterion_ps(outputs, y_batch)
                recording.log_metric("Sample_loss", sample_loss.tolist(), step=e)
            except (ValueError, RuntimeError):
                pass  # per-sample loss undefined for this model/target shape

            # margin / correctness / true-class probability per sample:
            # feeds the AUM, forgetting-events and cartography baselines
            try:
                targets = y_batch.argmax(dim=-1)
                idx = targets.unsqueeze(-1)
                true_logit = outputs.gather(-1, idx).squeeze(-1)
                highest_other = outputs.scatter(-1, idx, float("-inf")).max(dim=-1).values
                recording.log_metric("Sample_margin", (true_logit - highest_other).tolist(), step=e)
                recording.log_metric("Sample_correct", (outputs.argmax(dim=-1) == targets).tolist(), step=e)
                probs = torch.softmax(outputs, dim=-1)
                recording.log_metric("Sample_prob", probs.gather(-1, idx).squeeze(-1).tolist(), step=e)
            except (ValueError, RuntimeError, IndexError):
                pass  # margins undefined for this model/target shape

            loss.backward()
            optimizer.step()
            end_time = time.time()
            recording.log_metric("Step_time", end_time - step_time, step=e)

            grad_norm = compute_gradient_norm_per_layer(model)
            for k, v in grad_norm.items():
                recording.log_metric(f"Grad_norm_{k}", v, step=e)

            recording.log_metric("Indices", indices.tolist(), step=e)
            recording.log_metric("Loss", loss.item(), step=e)
            recording.log_metric("Outlier", is_outlier.tolist(), step=e)

            # recording.log_system_metrics(step=e)

        if checkpoint_path is not None:
            save_checkpoint(checkpoint_path, model, optimizer, e + 1)


def test_model(configs: RunConfig, model, criterion, test_loader):
    model.eval()
    acc_criterion = 0
    for _, _, X_batch, y_batch in tqdm(test_loader):
        X_batch, y_batch = X_batch.to(configs.run.device), y_batch.to(configs.run.device)
        outputs = model(X_batch)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, y_batch)
        acc_criterion += loss.item()

    return acc_criterion / len(test_loader)


def main(
    configs: RunConfig,
    config_path: str | None = None,
    run_dir: str | None = None,
    checkpoint_path: str | None = None,
    on_run_started=None,
):

    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["HF_DATASETS_CACHE"] = CACHE_PATH
    os.environ["TRANSFORMERS_CACHE"] = CACHE_PATH
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    LOAD = False

    set_seed(configs.run.seed)

    if configs.model.type == "granite":
        torch.set_default_dtype(torch.bfloat16)

    run = recording.start_run(experiment_name="canarywatch", save_dir=f"{CACHE_PATH}/prov", resume_dir=run_dir)
    if on_run_started is not None:
        on_run_started(run)

    if config_path is not None:
        recording.log_artifact(config_path)

    criterion = get_criterion(configs)
    if not LOAD:
        dataset = get_dataset(configs, split="train")
        train_loader = get_dataloader(configs, dataset)
        model = get_model(configs).to(configs.run.device)
        optimizer = get_optimizer(configs, model)

        start_epoch = 0
        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            start_epoch = load_checkpoint(checkpoint_path, model, optimizer)
            model = model.to(configs.run.device)
            recording.truncate_from(start_epoch)
            print(f"=== train: resuming from epoch {start_epoch} / {configs.run.epochs} ===")
        if start_epoch < configs.run.epochs:
            train_model(
                configs,
                model,
                criterion,
                optimizer,
                train_loader,
                start_epoch=start_epoch,
                checkpoint_path=checkpoint_path,
            )

        os.makedirs(f"{CACHE_PATH}/models", exist_ok=True)
        ckpt_path = (
            f"{CACHE_PATH}/models/{configs.model.type}_{configs.dataset.type}_"
            f"seed{configs.run.seed}_shuffle{configs.dataset.shuffle}.pth"
        )
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

    # configs.dataset.batch_size = 8
    # model = torch.load(f"final_model_shuffle_{configs.dataset.shuffle}.pth", weights_only=False)
    # dataset = get_dataset(configs, split="test")
    # test_loader = get_dataloader(configs, dataset)
    # stat = test_model(configs, model, criterion, test_loader)
    # print(stat)

    recording.end_run()

    calculate_metrics(configs)


def cli():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf")
    args = parser.parse_args()

    configs = RunConfig(args.conf)
    main(configs, config_path=args.conf)


if __name__ == "__main__":
    cli()
