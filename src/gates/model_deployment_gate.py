import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

from mlflow.client import MlflowClient

from deploy.deploy import (
    DEFAULT_ENDPOINT_NAME,
    Decision,
    ensure_champion_live,
    handle_promote_first,
    handle_reject,
    handle_shadow,
)
from utils.asset_utils import get_ml_client
from utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Executes the promotion / shadow-deployment decision"
    )
    p.add_argument(
        "--decision-input",
        type=str,
        required=True,
        help="Folder containing decision from promotion gate",
    )
    p.add_argument("--endpoint-name", type=str, default=DEFAULT_ENDPOINT_NAME)
    p.add_argument("--mirror-pct", type=int, default=10)
    p.add_argument("--instance-type", type=str, default="Standard_DS3_v2")
    p.add_argument(
        "--environment_name", type=str, default="gating-docker-context@latest"
    )

    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    setup_logging()
    with open(Path(args.decision_input) / "decision.json") as f:
        decision: Decision = json.load(f)

    mlflow_client = MlflowClient()
    ml_client = get_ml_client()

    ensure_champion_live(
        ml_client,
        mlflow_client,
        decision["model_name"],
        args.endpoint_name,
        args.instance_type,
        args.environment_name,
    )

    dispatch: dict[str, Callable[[], None]] = {
        "promote_first": lambda: handle_promote_first(
            ml_client, mlflow_client, decision, args
        ),
        "shadow": lambda: handle_shadow(ml_client, mlflow_client, decision, args),
        "reject": lambda: handle_reject(ml_client, mlflow_client, decision),
    }

    action = dispatch.get(decision["decision"])
    if action is None:
        raise ValueError(f"Unknown decision: {decision['decision']}")
    action()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
