import pytest

from promotion.promotion_logic import decide_promotion

# Healthy challenger numbers reused across cases
OK = {
    "challenger_f1": 0.80,
    "challenger_severe_recall": 0.80,
    "challenger_latency": 0.005,
}


def test_first_deployment_is_promoted():
    decision, _ = decide_promotion(**OK)
    assert decision == "promote_first"


def test_rejects_on_latency_even_if_everything_else_is_great():
    decision, reason = decide_promotion(**{**OK, "challenger_latency": 0.1})
    assert decision == "reject"
    assert "Latency" in reason


def test_first_deployment_still_rejected_below_severe_floor():
    decision, reason = decide_promotion(**OK, min_severe_recall=0.9)
    assert decision == "reject"
    assert "floor" in reason


def test_better_f1_goes_to_shadow():
    decision, _ = decide_promotion(**OK, champion_f1=0.75, champion_severe_recall=0.80)
    assert decision == "shadow"


@pytest.mark.parametrize("champion_f1", [0.80, 0.85])  # tie and worse both reject
def test_rejects_when_f1_not_strictly_better(champion_f1):
    decision, reason = decide_promotion(
        **OK, champion_f1=champion_f1, champion_severe_recall=0.80
    )
    assert decision == "reject"
    assert "did not beat" in reason


def test_rejects_when_severe_recall_regresses_despite_better_f1():
    decision, reason = decide_promotion(
        challenger_f1=0.90,  # much better macro F1...
        challenger_severe_recall=0.60,  # ...but misses far more Severe cases
        challenger_latency=0.005,
        champion_f1=0.80,
        champion_severe_recall=0.80,
    )
    assert decision == "reject"
    assert "Severe recall" in reason


def test_small_severe_recall_drop_within_tolerance_is_allowed():
    decision, _ = decide_promotion(
        challenger_f1=0.90,
        challenger_severe_recall=0.79,  # 1pt drop, tolerance is 2pt
        challenger_latency=0.005,
        champion_f1=0.80,
        champion_severe_recall=0.80,
    )
    assert decision == "shadow"


def test_severe_recall_drop_exactly_at_tolerance_is_allowed():
    # 0.5 and 0.25 are exactly representable, so no float rounding surprises
    decision, _ = decide_promotion(
        challenger_f1=0.90,
        challenger_severe_recall=0.50,
        challenger_latency=0.005,
        champion_f1=0.80,
        champion_severe_recall=0.75,
        max_severe_recall_drop=0.25,
    )
    assert decision == "shadow"
