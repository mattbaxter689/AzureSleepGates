import pytest
from conftest import MODEL

from utils import mlflow_utils
from utils.mlflow_utils import (
    assign_role,
    register_candidate,
    resolve_version_by_role,
)


def test_new_champion_replaces_old_one(registry):
    registry.add_version("1", "champion")
    registry.add_version("2", "candidate")

    assign_role(registry, MODEL, "2", "champion")

    assert registry.holders("champion") == ["2"]
    assert registry.role_of("1") == "archived_champion"


def test_new_challenger_replaces_old_one(registry):
    registry.add_version("2", "challenger")
    registry.add_version("3", "candidate")

    assign_role(registry, MODEL, "3", "challenger")

    assert registry.holders("challenger") == ["3"]
    assert registry.role_of("2") == "archived_challenger"


def test_assigning_the_same_role_twice_is_harmless(registry):
    registry.add_version("1", "champion")

    assign_role(registry, MODEL, "1", "champion")

    assert registry.holders("champion") == ["1"]
    assert registry.role_of("1") == "champion"


def test_candidates_are_not_exclusive(registry):
    registry.add_version("1")
    registry.add_version("2")

    assign_role(registry, MODEL, "1", "candidate")
    assign_role(registry, MODEL, "2", "candidate")

    assert registry.holders("candidate") == ["1", "2"]


@pytest.mark.parametrize(
    "role, stage",
    [
        ("candidate", "Staging"),
        ("challenger", "Staging"),
        ("champion", "Production"),
        ("archived_challenger", "Archived"),
        ("archived_champion", "Archived"),
    ],
)
def test_role_and_stage_are_always_set_together(registry, role, stage):
    registry.add_version("1")

    assign_role(registry, MODEL, "1", role)

    assert registry.role_of("1") == role
    assert registry.stage_of("1") == stage


def test_integer_versions_are_accepted(registry):
    registry.add_version("5")
    assign_role(registry, MODEL, 5, "champion")
    assert registry.role_of("5") == "champion"


def test_unknown_role_is_rejected(registry):
    registry.add_version("1")
    with pytest.raises(ValueError, match="Unknown role"):
        assign_role(registry, MODEL, "1", "chmapion")  # typo should not pass silently


def test_resolve_returns_none_when_no_holder(registry):
    assert resolve_version_by_role(registry, MODEL, "champion") is None


def test_resolve_prefers_highest_version_if_roles_are_duplicated(registry):
    registry.add_version("1", "champion")
    registry.add_version("4", "champion")
    registry.add_version("2", "champion")

    assert resolve_version_by_role(registry, MODEL, "champion").version == "4"


class TestRegisterCandidate:
    @pytest.fixture(autouse=True)
    def fake_register(self, monkeypatch, registry):
        self.registered = []

        def register_model(uri, name):
            self.registered.append((uri, name))
            version = str(len(registry.versions) + 1)
            registry.add_version(version)
            return type("MV", (), {"version": version})()

        monkeypatch.setattr(mlflow_utils.mlflow, "register_model", register_model)

    def test_below_baseline_registers_nothing(self, registry):
        registry.run_metrics["run1"] = {"best_val_f1": 0.50}

        assert register_candidate(registry, "run1", baseline_f1=0.70) is None
        assert self.registered == []

    def test_above_baseline_registers_a_candidate(self, registry):
        registry.run_metrics["run1"] = {"best_val_f1": 0.85}

        version = register_candidate(registry, "run1", baseline_f1=0.70)

        assert self.registered == [("runs:/run1/model", MODEL)]
        assert registry.role_of(version) == "candidate"

    def test_exactly_at_baseline_passes(self, registry):
        registry.run_metrics["run1"] = {"best_val_f1": 0.70}
        assert register_candidate(registry, "run1", baseline_f1=0.70) is not None

    def test_registering_a_candidate_does_not_disturb_champion_or_challenger(
        self, registry
    ):
        registry.add_version("1", "champion")
        registry.add_version("2", "challenger")
        registry.run_metrics["run1"] = {"best_val_f1": 0.90}

        register_candidate(registry, "run1")

        assert registry.holders("champion") == ["1"]
        assert registry.holders("challenger") == ["2"]

    def test_missing_metric_is_an_error_not_a_silent_reject(self, registry):
        registry.run_metrics["run1"] = {}
        with pytest.raises(ValueError, match="best_val_f1"):
            register_candidate(registry, "run1")
