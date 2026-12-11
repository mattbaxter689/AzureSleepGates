import argparse
import json
import logging
import time
from pathlib import Path

import mlflow
import mlflow.pyfunc
from mlflow.client import MlflowClient
from sklearn.metrics import f1_score, recall_score

from data.preprocessing import TARGET_COL, load_data, load_final_run_output
from deploy.deploy import Decision
from promotion.promotion_logic import decide_promotion
from utils.logging_utils import setup_logging
from utils.mlflow_utils import resolve_version_by_role, MODEL_NAME, register_candidate

logger = logging.getLogger(__name__)


def severe_recall(y_true, preds) -> float:
    return float(recall_score(y_true, preds, labels=["Severe"], average=None)[0])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model Promotion Gate")
    p.add_argument(
        "--final-run-id",
        type=str,
        required=True,
        help="Run id from final model training round",
    )
    p.add_argument(
        "--processed-data",
        type=str,
        required=True,
        help="Processed data from data version step",
    )
    p.add_argument(
        "--decision-output",
        type=str,
        required=True,
        help="Output folder containing gate decision",
    )

    return p.parse_args()


def write_decision(output_dir: str, decision: Decision) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "decision.json", "w") as f:
        json.dump(decision, f, indent=2)


def run(args: argparse.Namespace) -> None:

    setup_logging()
    client = MlflowClient()

    run_id = load_final_run_output(args.final_run_id)
    logger.info(f"Loaded run id from final model training: {run_id}")

    # register the new model and tag as challenger for now
    challenger_version = register_candidate(client, run_id)
    if challenger_version is None:
        reason = "Run did not clear the baseline F1 gate; not registered"
        logger.info(f"Gate decision: reject ({reason})")
        write_decision(
            args.decision_output,
            {
                "decision": "reject",
                "reason": reason,
                "model_name": MODEL_NAME,
                "challenger_version": None,
                "champion_version": None,
                "challenger_f1": None,
                "champion_f1": None,
                "challenger_severe_recall": None,
                "champion_severe_recall": None,
                "challenger_latency_ms": None,
            },
        )
        return

    logger.info(f"Registered candidate version {challenger_version}")

    logger.info("Loading test data")
    _, _, test = load_data(args.processed_data)
    X_test = test.drop(columns=[TARGET_COL])
    y_true = test[TARGET_COL]

    challenger_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{challenger_version}"
    )

    start_time = time.time()
    challenger_preds = challenger_model.predict(X_test)
    challenger_latency = (time.time() - start_time) / len(X_test)
    challenger_f1 = f1_score(y_true, challenger_preds, average="macro")
    challenger_severe = severe_recall(y_true, challenger_preds)
    logger.info(
        f"Challenger v{challenger_version}: f1={challenger_f1:.4f}, "
        f"severe_recall={challenger_severe:.4f}, "
        f"latency={challenger_latency * 1000:.2f}ms"
    )

    champion_mv = resolve_version_by_role(client, MODEL_NAME, "champion")
    is_first_deployment = champion_mv is None
    champion_version = None
    champion_f1 = None
    champion_severe = None

    if is_first_deployment:
        logger.info("No active champion found. Treating as first deployment")
    else:
        champion_version = champion_mv.version
        champion_model = mlflow.pyfunc.load_model(
            f"models:/sleep_disorder_classifier/{champion_version}"
        )
        champion_preds = champion_model.predict(X_test)
        champion_f1 = f1_score(y_true, champion_preds, average="macro")
        champion_severe = severe_recall(y_true, champion_preds)
        logger.info(
            f"Champion v{champion_version}: f1={champion_f1:.4f}, "
            f"severe_recall={champion_severe:.4f}"
        )

    decision, reason = decide_promotion(
        challenger_f1=challenger_f1,
        challenger_severe_recall=challenger_severe,
        challenger_latency=challenger_latency,
        champion_f1=champion_f1,
        champion_severe_recall=champion_severe,
    )

    logger.info(f"Gate decision: {decision} ({reason})")

    # This should live inside a pydantic base model or dataclass
    output: Decision = {
        "decision": decision,
        "reason": reason,
        "model_name": MODEL_NAME,
        "challenger_version": challenger_version,
        "champion_version": champion_version,
        "challenger_f1": challenger_f1,
        "champion_f1": champion_f1,
        "challenger_severe_recall": challenger_severe,
        "champion_severe_recall": champion_severe,
        "challenger_latency_ms": challenger_latency * 1000,
    }

    write_decision(args.decision_output, output)


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
