import argparse
import logging

from mlflow.client import MlflowClient

from deploy.deploy import DEFAULT_ENDPOINT_NAME, promote_challenger
from utils.asset_utils import get_ml_client
from utils.logging_utils import setup_logging
from utils.mlflow_utils import MODEL_NAME

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Promote the shadow challenger to champion")
    p.add_argument("--model-name", type=str, default=MODEL_NAME)
    p.add_argument("--endpoint-name", type=str, default=DEFAULT_ENDPOINT_NAME)
    p.add_argument("--instance-type", type=str, default="Standard_DS3_v2")
    p.add_argument(
        "--environment_name", type=str, default="gating-docker-context@latest"
    )
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    setup_logging()
    promote_challenger(
        get_ml_client(),
        MlflowClient(),
        args.model_name,
        args.endpoint_name,
        args.instance_type,
        args.environment_name,
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
