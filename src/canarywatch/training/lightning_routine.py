import argparse
import os
import time

import lightning as L
import torch
from dotenv import load_dotenv

from canarywatch import recording
from canarywatch.config import RunConfig
from canarywatch.getters import get_criterion, get_dataloader, get_dataset, get_model, get_optimizer
from canarywatch.paths import CACHE_PATH


def main(configs: RunConfig, config_path: str | None = None):

    # os.environ["NCCL_DEBUG"] = "INFO"
    # os.environ["MASTER_ADDR"] = "localhost"
    # os.environ["MASTER_PORT"] = "50000"
    os.environ["MAX_JOBS"] = "4"
    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["HF_DATASETS_CACHE"] = CACHE_PATH
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    L.seed_everything(configs.run.seed)
    # os.environ['TORCH_CUDA_ARCH_LIST'] = "7.0 7.5 8.0"

    recording.start_run(experiment_name="canarywatch", save_dir=f"{CACHE_PATH}/prov")

    if config_path is not None:
        recording.log_artifact(config_path)

    dataset = get_dataset(configs)
    train_loader = get_dataloader(configs, dataset)

    m = LitAutoEncoder(configs)
    trainer = L.Trainer(
        max_epochs=configs.run.epochs,
        accelerator="gpu",
        strategy="deepspeed_stage_3",
        # strategy="fsdp",
        precision="bf16-true",
        # plugins=precision,
        default_root_dir=CACHE_PATH,
        devices=1,
        limit_val_batches=0,
        # limit_train_batches=1,
        limit_test_batches=0,
        logger=[],
    )
    trainer.fit(model=m, train_dataloaders=train_loader)

    os.makedirs(f"{CACHE_PATH}/models", exist_ok=True)
    trainer.save_checkpoint(
        f"{CACHE_PATH}/models/{configs.model.type}_{configs.dataset.type}_seed{configs.run.seed}.ckpt"
    )

    recording.end_run()

    # calculate_metrics(configs)


class LitAutoEncoder(L.LightningModule):
    def __init__(self, configs: RunConfig):
        super().__init__()
        self.configs = configs
        self.model = get_model(configs)
        self.criterion = get_criterion(configs)
        self.criterion_ps = get_criterion(configs, reduction="none")

    def training_step(self, batch, batch_idx):
        step_time = time.time()

        indices, is_outlier, X_batch, y_batch = batch

        if self.configs.dataset.type in ["mnist"] and self.configs.model.type in ["tinyvit"]:
            X_batch = torch.cat([X_batch, X_batch, X_batch], dim=1)
        x_hat, loss = self.model(X_batch, None)
        if loss is None:
            if self.configs.model.type in ["tinyvit"]:
                y_batch = y_batch.float()

            loss = self.criterion(x_hat, y_batch)  # / 30522

        try:
            sample_loss = self.criterion_ps(x_hat, y_batch)
            recording.log_metric("Sample_loss", sample_loss.tolist(), step=self.current_epoch)
        except (ValueError, RuntimeError):
            pass  # per-sample loss undefined for this model/target shape

        # backward_time = time.time()
        # self.manual_backward(loss)
        # g1, g2 = compute_gradient_norm(self.model.model), compute_gradient_norm_deepspeed(self.model.model)
        # print(g1, g2)

        # optim_time = time.time()
        # optimizer.step()

        end_time = time.time()
        recording.log_metric("Step_time", end_time - step_time, step=self.current_epoch)
        recording.log_metric("Indices", indices.tolist(), step=self.current_epoch)
        recording.log_metric("Loss", loss.item(), step=self.current_epoch)
        recording.log_metric("Outlier", is_outlier.tolist(), step=self.current_epoch)
        recording.log_system_metrics(step=self.current_epoch)
        # self.log("Loss", loss.item())

        return loss

    def configure_optimizers(self):
        optimizer = get_optimizer(self.configs, self.model)
        return {
            "optimizer": optimizer,
        }


def cli():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf")
    args = parser.parse_args()

    configs = RunConfig(args.conf)
    main(configs, config_path=args.conf)


if __name__ == "__main__":
    cli()
