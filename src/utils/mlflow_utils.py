import datetime
import json
import logging
import os
import tempfile
from pathlib import Path

import mlflow
from mlflow.client import MlflowClient
from mlflow.entities.model_registry import ModelVersion

logger = logging.getLogger(__name__)


def get_baseline_stats() -> dict[str, float]:
    client = MlflowClient()

    run_id = os.environ["AZUREML_RUN_ID"]
    experiment_id = client.get_run(run_id).info.experiment_id

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="""
            attributes.status = 'FINISHED'
            and tags.gate = 'data-versioning'
            and tags.gate_status = 'PASSED'
        """,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError("No finished data-versioning-gate run found")

    logger.info("Run found")
    run_id = runs[0].info.run_id
    artifact_path = client.download_artifacts(run_id, "baseline/baseline.json")
    logger.info("Baseline artifacts downloaded")
    return json.loads(Path(artifact_path).read_text())


MODEL_NAME = "sleep_disorder_classifier"
ROLE_TAG = "deployment_role"

# Every role a model version can hold, and the registry stage that goes along with it.
# Rules and stages are always set together
ROLE_STAGES = {
    "candidate": "Staging",
    "challenger": "Staging",
    "champion": "Production",
    "archived_challenger": "Archived",
    "archived_champion": "Archived",
}

# Roles only one version may hold at a time. When a version takes one, whoever held it
# before is moved to the matching archived role.
EXCLUSIVE_ROLES = {
    "challenger": "archived_challenger",
    "champion": "archived_champion",
}


def list_versions_by_role(
    client: MlflowClient, model_name: str, role: str
) -> list[ModelVersion]:
    """
    All versions of the model currently tagged with the given role
    """
    return list(
        client.search_model_versions(
            f"name='{model_name}' and tags.{ROLE_TAG}='{role}'"
        )
    )


def _set_role(client: MlflowClient, model_name: str, version: str, role: str) -> None:
    """
    Set a version's role tag and its matching registry stage
    """
    client.set_model_version_tag(model_name, version, ROLE_TAG, role)
    client.transition_model_version_stage(
        name=model_name, version=version, stage=ROLE_STAGES[role]
    )


def assign_role(
    client: MlflowClient, model_name: str, version: str | int, role: str
) -> None:
    """
    Give a model version a role. This is the only place a role is assigned.

    For any exclusive roles (champion and challenger) the previous holder is moved to the archived role.
    The new holder is set first: if something fails midway there are briefly two holders rather than none.
    resolve_version_by_role handles picking the newest version
    """
    if role not in ROLE_STAGES:
        raise ValueError(f"Unknown role '{role}'. Expected one of {list(ROLE_STAGES)}")

    version = str(version)
    _set_role(client, model_name, version, role)

    archived_role = EXCLUSIVE_ROLES.get(role)
    if archived_role is None:
        return

    for previous in list_versions_by_role(client, model_name, role):
        if str(previous.version) != version:
            logger.info(
                f"v{previous.version} loses role '{role}' -> '{archived_role}' "
                f"(replaced by v{version})"
            )
            _set_role(client, model_name, str(previous.version), archived_role)


def register_candidate(
    client: MlflowClient,
    run_id: str,
    model_name: str = MODEL_NAME,
    baseline_f1: float = 0.7,
) -> str | None:
    """
    Register the final model as a new version with the 'candidate' role, if it clears baseline F1.
    Returns the new version or None if it did not clear it, where nothing would be registered

    The candidate only becomes 'challenger' once the promotion gate approces it and it is actually
    deployed as a shadow
    """
    logger.info(f"Validating candidate for run: {run_id}")
    val_f1 = client.get_run(run_id).data.metrics.get("best_val_f1")

    if val_f1 is None:
        raise ValueError(
            f"Run {run_id} has no 'best_val_f1' metric; cannot apply baseline gate"
        )

    if val_f1 < baseline_f1:
        logger.info(
            f"Run {run_id} failed baseline gate: f1={val_f1:.4f} < {baseline_f1:.4f}"
        )
        return None

    logger.info("Registering candidate model version")
    version = mlflow.register_model(f"runs:/{run_id}/model", model_name).version
    assign_role(client, model_name, version, "candidate")

    return version


def resolve_version_by_role(
    client: MlflowClient, model_name: str, role: str
) -> ModelVersion | None:
    """
    Return the ModelVersion currently tagged deployment_role=<role> for
    the given model, or None if no version is available
    """
    versions = list_versions_by_role(client, model_name, role)

    if not versions:
        return None

    if len(versions) > 1:
        logger.warning(
            f"Multiple versions of '{model_name}' tagged deployment_role={role}: "
            f"{[v.version for v in versions]}. Using the highest version number. "
            f"This usually means a previous promotion/retire step didn't fully "
            f"clear the old tag -- worth checking the run logs from that step."
        )

    return max(versions, key=lambda v: int(v.version))


def _dict_to_md_table(d: dict) -> str:
    """
    parse dictionary to markdown table format
    """
    return "\n".join(f"| {k} | {v} |" for k, v in d.items())


def generate_model_card(
    framework_version: str,
    run_id: str,
    dataset_uri: str,
    features: list[str],
    git_sha: str,
    params: dict[str, float | int],
    metrics: dict[str, float | int],
) -> str:
    """
    Generate a model card in markdown format associated with the model.
    This will help maintain record and track in case of auditing purposes
    """

    params_table = _dict_to_md_table(params)
    metrics_table = _dict_to_md_table(metrics)

    return f"""# Model Card: sleep_disorder_classifier 

## Model Details
    - **Name:** sleep_disorder_classifier
    - **Type:** PyTorch lightning Classifier
    - **Author(s):** Matthew
    - **Date:** {datetime.datetime.now(datetime.UTC)}
    - **Framework:** PyTorch Lightning / PyTorch {framework_version}
    - **MLflow Run ID:** {run_id}
    - ** Git SHA**: {git_sha}

## Intended Use
    To classify people and their sleep data to assess their risks of 
    obtaining a sleep disorder, based upon sleep metrics collected.

## Training Data
    - **Version/URI:** {dataset_uri}
    - **Features:** {features}

## Training Configuration
    | Parameter | Value |
    |---|---|
    {params_table}

## Evaluation Metrics
    | Metric | Value |
    |---|---|
    {metrics_table}

## Limitations & Ethical Considerations
    This should only be used to assess sleep disorder probability, and only this.
    It should not be used in any sense beyond these means.
    """


def generate_model_card_and_save(
    framework_version: str,
    run_id: str,
    dataset_uri: str,
    git_sha: str,
    features: list[str],
    params: dict[str, float | int],
    metrics: dict[str, float | int],
) -> str:
    """
    Write the model card to disk and return its path as a string.

    The file is written to a directory created with mkdtemp (not a
    TemporaryDirectory context manager), so it still exists when
    mlflow.pyfunc.log_model copies it into the model artifacts.
    """
    card_md = generate_model_card(
        framework_version, run_id, dataset_uri, features, git_sha, params, metrics
    )

    card_path = Path(tempfile.mkdtemp()) / "model_card.md"
    card_path.write_text(card_md)

    return str(card_path)
