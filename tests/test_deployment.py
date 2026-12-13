import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import MODEL

from deploy.deploy import (
    handle_promote_first,
    handle_reject,
    handle_shadow,
    promote_challenger,
)
from gates import model_deployment_gate, model_promotion_gate

ARGS = SimpleNamespace(
    endpoint_name="ep",
    instance_type="Standard_DS3_v2",
    environment_name="env@latest",
    mirror_pct=10,
)


def decision(kind, challenger="3", champion="2"):
    return {
        "decision": kind,
        "reason": "test",
        "model_name": MODEL,
        "challenger_version": challenger,
        "champion_version": champion,
        "challenger_f1": 0.9,
        "champion_f1": 0.8,
        "challenger_severe_recall": 0.9,
        "champion_severe_recall": 0.8,
        "challenger_latency_ms": 1.0,
    }


def deployed(ml_client) -> dict[str, str]:
    """{deployment name: model} for every deployment the handler created/updated."""
    calls = ml_client.online_deployments.begin_create_or_update.call_args_list
    return {c.args[0].name: c.args[0].model for c in calls}


@pytest.fixture
def ml_client():
    return MagicMock()


def endpoint_of(ml_client):
    return ml_client.online_endpoints.get.return_value


class TestPromoteFirst:
    def test_deploys_champion_and_records_role(self, ml_client, registry):
        registry.add_version("1", "candidate")

        handle_promote_first(
            ml_client, registry, decision("promote_first", "1", None), ARGS
        )

        assert deployed(ml_client) == {"champion": f"azureml:{MODEL}:1"}
        assert endpoint_of(ml_client).traffic == {"champion": 100}
        assert registry.role_of("1") == "champion"
        assert registry.stage_of("1") == "Production"

    def test_role_is_not_recorded_if_deployment_fails(self, ml_client, registry):
        registry.add_version("1", "candidate")
        ml_client.online_deployments.begin_create_or_update.side_effect = RuntimeError

        with pytest.raises(RuntimeError):
            handle_promote_first(
                ml_client, registry, decision("promote_first", "1", None), ARGS
            )

        assert registry.role_of("1") == "candidate"


class TestShadow:
    def test_deploys_both_models_and_mirrors_traffic(self, ml_client, registry):
        registry.add_version("2", "champion")
        registry.add_version("3", "candidate")

        handle_shadow(ml_client, registry, decision("shadow"), ARGS)

        assert deployed(ml_client) == {
            "champion": f"azureml:{MODEL}:2",
            "challenger": f"azureml:{MODEL}:3",
        }
        endpoint = endpoint_of(ml_client)
        assert endpoint.traffic == {"champion": 100, "challenger": 0}
        assert endpoint.mirror_traffic == {"challenger": 10}

    def test_new_challenger_replaces_the_previous_one(self, ml_client, registry):
        registry.add_version("2", "champion")
        registry.add_version("1", "challenger")
        registry.add_version("3", "candidate")

        handle_shadow(ml_client, registry, decision("shadow"), ARGS)

        assert registry.holders("challenger") == ["3"]
        assert registry.role_of("1") == "archived_challenger"
        assert registry.holders("champion") == ["2"]


class TestReject:
    def test_archives_the_candidate(self, ml_client, registry):
        registry.add_version("3", "candidate")

        handle_reject(ml_client, registry, decision("reject"))

        assert registry.role_of("3") == "archived_challenger"
        ml_client.models.archive.assert_called_once_with(name=MODEL, version="3")

    def test_unregistered_candidate_needs_no_cleanup(self, ml_client, registry):
        handle_reject(ml_client, registry, decision("reject", challenger=None))

        ml_client.models.archive.assert_not_called()


class TestPromoteChallenger:
    def test_cuts_over_to_the_challenger(self, ml_client, registry):
        registry.add_version("2", "champion")
        registry.add_version("3", "challenger")

        version = promote_challenger(ml_client, registry, MODEL, "ep", "type", "env")

        assert version == "3"
        assert deployed(ml_client) == {"champion": f"azureml:{MODEL}:3"}
        endpoint = endpoint_of(ml_client)
        assert endpoint.traffic == {"champion": 100}
        assert endpoint.mirror_traffic == {}
        ml_client.online_deployments.begin_delete.assert_called_once_with(
            name="challenger", endpoint_name="ep"
        )
        assert registry.holders("champion") == ["3"]
        assert registry.role_of("2") == "archived_champion"

    def test_fails_clearly_when_there_is_no_challenger(self, ml_client, registry):
        registry.add_version("2", "champion")

        with pytest.raises(RuntimeError, match="No challenger"):
            promote_challenger(ml_client, registry, MODEL, "ep", "type", "env")

        ml_client.online_deployments.begin_create_or_update.assert_not_called()


class TestDeploymentGateEntrypoint:
    """Runs the gate the way Azure does: only --decision-input is passed."""

    def run_gate(self, tmp_path, monkeypatch, registry, ml_client, payload):
        (tmp_path / "decision.json").write_text(json.dumps(payload))
        monkeypatch.setattr(sys, "argv", ["gate", "--decision-input", str(tmp_path)])
        monkeypatch.setattr(model_deployment_gate, "MlflowClient", lambda: registry)
        monkeypatch.setattr(model_deployment_gate, "get_ml_client", lambda: ml_client)
        model_deployment_gate.run(model_deployment_gate.parse_args())

    def test_promote_first(self, tmp_path, monkeypatch, registry, ml_client):
        registry.add_version("1", "candidate")
        self.run_gate(
            tmp_path,
            monkeypatch,
            registry,
            ml_client,
            decision("promote_first", "1", None),
        )
        assert registry.role_of("1") == "champion"

    def test_shadow(self, tmp_path, monkeypatch, registry, ml_client):
        registry.add_version("2", "champion")
        registry.add_version("3", "candidate")
        self.run_gate(tmp_path, monkeypatch, registry, ml_client, decision("shadow"))
        assert registry.role_of("3") == "challenger"

    def test_reject(self, tmp_path, monkeypatch, registry, ml_client):
        registry.add_version("3", "candidate")
        self.run_gate(tmp_path, monkeypatch, registry, ml_client, decision("reject"))
        assert registry.role_of("3") == "archived_challenger"

    def test_unknown_decision_is_an_error(
        self, tmp_path, monkeypatch, registry, ml_client
    ):
        with pytest.raises(ValueError, match="Unknown decision"):
            self.run_gate(tmp_path, monkeypatch, registry, ml_client, decision("???"))


def test_promotion_gate_rejects_cleanly_below_baseline(tmp_path, monkeypatch, registry):
    registry.run_metrics["run1"] = {"best_val_f1": 0.10}
    monkeypatch.setattr(model_promotion_gate, "MlflowClient", lambda: registry)
    monkeypatch.setattr(model_promotion_gate, "load_final_run_output", lambda _: "run1")
    monkeypatch.setattr(
        model_promotion_gate.mlflow.pyfunc,
        "load_model",
        MagicMock(side_effect=AssertionError("should not load a model")),
    )
    args = SimpleNamespace(
        final_run_id="x", processed_data="y", decision_output=str(tmp_path)
    )

    model_promotion_gate.run(args)

    written = json.loads((tmp_path / "decision.json").read_text())
    assert written["decision"] == "reject"
    assert written["challenger_version"] is None
    assert registry.versions == {}  # nothing was registered
