import re
from types import SimpleNamespace

import pytest

MODEL = "sleep_disorder_classifier"


class FakeRegistry:
    """
    In-memory stand-in for the parts of MlflowClient the role logic uses:
    model version tags + stages, version search by tag, and run metrics.
    """

    def __init__(self):
        self.versions: dict[str, dict] = {}
        self.run_metrics: dict[str, dict] = {}

    # ---- test helpers ----
    def add_version(self, version: str, role: str | None = None) -> None:
        tags = {"deployment_role": role} if role else {}
        self.versions[str(version)] = {"tags": tags, "stage": "None"}

    def role_of(self, version: str) -> str | None:
        return self.versions[str(version)]["tags"].get("deployment_role")

    def stage_of(self, version: str) -> str:
        return self.versions[str(version)]["stage"]

    def holders(self, role: str) -> list[str]:
        return sorted(v for v in self.versions if self.role_of(v) == role)

    # ---- MlflowClient API ----
    def set_model_version_tag(self, name, version, key, value):
        self.versions[str(version)]["tags"][key] = value

    def transition_model_version_stage(self, name, version, stage):
        self.versions[str(version)]["stage"] = stage

    def search_model_versions(self, filter_string):
        role = re.search(r"tags\.deployment_role='([^']+)'", filter_string).group(1)
        return [
            SimpleNamespace(version=v, tags=d["tags"], current_stage=d["stage"])
            for v, d in self.versions.items()
            if d["tags"].get("deployment_role") == role
        ]

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(metrics=self.run_metrics[run_id]))


@pytest.fixture
def registry():
    return FakeRegistry()
