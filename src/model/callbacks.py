import json
import logging
import os
from model.classifier import SleepClassifier
import torch
import numpy as np
import lightning
import lightning.pytorch as pl
import mlflow
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
    Timer,
)
from datetime import timedelta
from pathlib import Path

from model.calibration import fit_calibration
from model.pyfunc_wrapper import SleepRiskPredictor
from torch.utils.data import DataLoader
from utils.mlflow_utils import generate_model_card_and_save

logger = logging.getLogger(__name__)


class StopInfoCallback(Callback):
    """
    At the end of training, log how the run ended: how many epochs it ran,
    whether it stopped early, and total training time
    """

    def __init__(self, early_stopping: EarlyStopping, timer: Timer) -> None:
        super().__init__()
        self._early_stopping = early_stopping
        self._timer = timer

    def on_train_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        if not mlflow.active_run():
            logger.warning("No active MLFlow run active - information not logged")
            return

        mlflow.log_metrics(
            {
                "epochs_trained": trainer.current_epoch,
                "early_stopped": float(self._early_stopping.stopped_epoch > 0),
                "train_seconds": self._timer.time_elapsed("train"),
            }
        )


@torch.no_grad()
def collect_logits(
    model: SleepClassifier, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval().to(device)
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)

    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


class MlflowArtifactCallback(Callback):
    """
    At the end of training the final model, automatically log the
    best checkpoint as well a scaler and label encoder as a unified
    pyfunc model
    """

    def __init__(
        self,
        checkpoint_callback: ModelCheckpoint,
        scaler_path: str,
        label_encoder_path: str,
        features: list[str],
        dataset_uri: str,
        git_sha: str,
        val_loader: DataLoader | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self._ckpt_cb = checkpoint_callback
        self._scaler_path = scaler_path
        self._label_encoder_path = label_encoder_path
        self.features = features
        self.dataset_uri = dataset_uri
        self.git_sha = git_sha
        self._val_loader = val_loader
        self._class_weights = class_weights

        self._best_score: float | None = None
        self._best_metrics: dict[str, float] = {}

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:

        if trainer.sanity_checking:
            return

        monitor = self._ckpt_cb.monitor
        score = trainer.callback_metrics.get(monitor)
        if score is None:
            return

        score = float(score)
        is_max = self._ckpt_cb.mode == "max"
        improved = (
            self._best_score is None
            or (is_max and score > self._best_score)
            or (not is_max and score < self._best_score)
        )
        if improved:
            self._best_score = score
            self._best_metrics = {
                k: float(v) for k, v in trainer.callback_metrics.items()
            }
            self._best_metrics["best_epoch"] = float(trainer.current_epoch)

    def _fit_and_save_calibration(self, best_ckpt_path: str) -> str:
        """
        Fit prior correct and temperature scaling on the validation set using the BEST
        checkpoint. Save it as json, and log the before / after calibration metrics to mlflow
        """

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_model = SleepClassifier.load_from_checkpoint(
            best_ckpt_path, map_location=device
        )
        logits, labels = collect_logits(best_model, self._val_loader, device)

        weights = (
            None if self._class_weights is None else self._class_weights.cpu().numpy()
        )
        calibration = fit_calibration(logits, labels, class_weights=weights)

        path = Path(best_ckpt_path).parent / "calibration.json"
        path.write_text(json.dumps(calibration, indent=2))

        mlflow.log_metric("calibration_temperature", calibration["temperature"])
        mlflow.log_metrics(
            {f"calibration_{k}": v for k, v in calibration["metrics"].items()}
        )
        logger.info(f"Calibration fitted: {json.dumps(calibration['metrics'])}")

        return str(path)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:

        best_ckpt_path = self._ckpt_cb.best_model_path

        if not mlflow.active_run():
            logger.warning("No active mlflow run - model not logged to mlflow")
            return

        if best_ckpt_path:

            # Use metrics from the best epoch, not the last one
            if self._best_metrics:
                final_metrics = self._best_metrics
            else:
                logger.warning(
                    "No best epoch metrics recorded. Falling back to last epoch metrics"
                )
                final_metrics = {
                    k: float(v) for k, v in trainer.callback_metrics.items()
                }

            params = dict(pl_module.hparams)
            datamodule = getattr(trainer, "datamodule", None)
            batch_size = (
                getattr(datamodule, "batch_size", None)
                if datamodule is not None
                else None
            )
            params.update({"max_epochs": trainer.max_epochs, "batch_size": batch_size})
            model_card = generate_model_card_and_save(
                lightning.__version__,
                mlflow.active_run().info.run_id,
                self.dataset_uri,
                self.git_sha,
                self.features,
                params,
                final_metrics,
            )

            logger.info("Packaging model and scaler into custom PyFunc model")

            # define the artifacts to map to mlflow
            artifacts = {
                "checkpoint": best_ckpt_path,
                "scaler": self._scaler_path,
                "label_encoder": self._label_encoder_path,
                "model_card": model_card,
            }

            if self._val_loader is not None:
                artifacts["calibration"] = self._fit_and_save_calibration(
                    best_ckpt_path
                )

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=SleepRiskPredictor(),
                artifacts=artifacts,
                code_path=[os.path.join(os.path.dirname(__file__), "classifier.py")],
            )

            logger.info("Successfully logged unified PyFunc asset to MlFlow")
        else:
            logger.error(
                "ModelCheckpoint callback did not return a valid best path. PyFunc logging aborted"
            )


def make_early_stopping(patience: int = 10, monitor: str = "val_f1") -> EarlyStopping:
    """Stop training when val_f1 does not improve for `patience` epochs."""
    return EarlyStopping(
        monitor=monitor,
        mode="max",
        patience=patience,
        verbose=True,
        min_delta=1e-4,
    )


def make_lr_monitor() -> LearningRateMonitor:
    """
    Log the learning rate each epoch for cosine schedule to show up in MlFlow
    """
    return LearningRateMonitor(logging_interval="epoch")


def make_timer(max_minutes: int = 30) -> Timer:
    """
    Hard cap on training time to protect compute spend. Checked at the end of each epoch,
    so training stops cleanly
    """
    return Timer(duration=timedelta(minutes=max_minutes), interval="epoch")


def make_checkpoint(
    dirpath: str,
    monitor: str = "val_f1",
    filename: str = "best-{epoch:02d}-{val_f1:.4f}",
    save_top_k: int = 1,
) -> ModelCheckpoint:
    """
    Save the top-k checkpoints by `monitor` metric.
    The `best_model_path` attribute gives the path to the best checkpoint.
    """
    return ModelCheckpoint(
        dirpath=dirpath,
        filename=filename,
        monitor=monitor,
        mode="max",
        save_top_k=save_top_k,
        save_last=True,
        verbose=True,
    )


def make_artifact_callback(
    ckpt_cb: ModelCheckpoint,
    scaler_path: str,
    encoder_path: str,
    features: list[str],
    dataset_uri: str,
    git_sha: str,
    val_loader: DataLoader | None = None,
    class_weights: torch.Tensor | None = None,
) -> MlflowArtifactCallback:
    """
    Autolog best model to Azure ML MLflow on training completion
    based on best checkpoint. Includes associated meta data, model card
    and scalers
    """
    return MlflowArtifactCallback(
        ckpt_cb,
        scaler_path=str(scaler_path),
        label_encoder_path=str(encoder_path),
        features=features,
        dataset_uri=dataset_uri,
        git_sha=git_sha,
        val_loader=val_loader,
        class_weights=class_weights,
    )


def make_stopinfo_callback(
    timer: Timer, early_stopping: EarlyStopping
) -> StopInfoCallback:
    return StopInfoCallback(early_stopping=early_stopping, timer=timer)
