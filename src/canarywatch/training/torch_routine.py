import argparse
import os
import time

import deepspeed
import torch
from dotenv import load_dotenv
from tqdm import tqdm

from canarywatch import recording
from canarywatch.config import RunConfig
from canarywatch.getters import get_criterion, get_dataset, get_model, get_optimizer
from canarywatch.paths import CACHE_PATH
from canarywatch.training.distributed import cleanup, get_rank, setup, to_distributed_dataloader
from canarywatch.training.seed import set_seed


def train_model(configs: RunConfig, model, criterion, optimizer, train_loader):
    model.train()
    for e in range(configs.run.epochs):
        for indices, is_outlier, X_batch, y_batch in tqdm(train_loader):
            step_time = time.time()
            # optimizer.zero_grad()

            X_batch, y_batch = X_batch.to(configs.run.device), y_batch.to(configs.run.device)

            # outputs, loss = model(X_batch)
            # if loss is None:
            #     loss = criterion(outputs, y_batch)

            loss = model((X_batch, y_batch))

            backward_time = time.time()
            # loss.backward()
            model.backward(loss)

            optim_time = time.time()
            # optimizer.step()
            model.step()

            end_time = time.time()

            recording.log_metric("Step_time", end_time - step_time, step=e)
            recording.log_metric("Backward_time", end_time - backward_time, step=e)
            recording.log_metric("Optim_step_time", end_time - optim_time, step=e)
            recording.log_metric("Indices", indices.tolist(), step=e)
            recording.log_metric("Loss", loss.item(), step=e)
            recording.log_metric("Outlier", is_outlier.tolist(), step=e)


def main(configs: RunConfig):

    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["HF_DATASETS_CACHE"] = CACHE_PATH

    setup()

    set_seed(configs.run.seed)

    torch.set_default_dtype(torch.bfloat16)

    recording.start_run(experiment_name="canarywatch", save_dir=f"{CACHE_PATH}/prov", rank=get_rank())

    dataset = get_dataset(configs)
    # train_loader = get_dataloader(configs, dataset)
    train_loader = to_distributed_dataloader(dataset, batch_size=configs.dataset.batch_size)

    model = get_model(configs).to(configs.run.device)
    # model = FSDP(model) #auto_wrap_policy=size_based_auto_wrap_policy,

    model, optimizer, _, _ = deepspeed.initialize(model=model)

    criterion = get_criterion(configs).to(configs.run.device)
    optimizer = get_optimizer(configs, model)

    train_model(configs, model, criterion, optimizer, train_loader)

    # TODO: per-sample loss logging is not possible here because the
    # DeepSpeed engine returns only the aggregated batch loss.
    os.makedirs(f"{CACHE_PATH}/models", exist_ok=True)
    try:
        torch.save(
            model.state_dict(),
            f"{CACHE_PATH}/models/{configs.model.type}_{configs.dataset.type}_seed{configs.run.seed}.pth",
        )
    except Exception as e:
        print(f"Checkpoint saving failed: {e}")

    recording.end_run()

    cleanup()

    # calculate_metrics(configs)


def cli():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf")
    args = parser.parse_args()

    configs = RunConfig(args.conf)
    main(configs)


if __name__ == "__main__":
    cli()
