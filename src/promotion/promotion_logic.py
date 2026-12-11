LATENCY_THRESHOLD = 0.015  # seconds per row

# Severe-class guardrails. Tune these after you've seen your baseline:
# - the test set has ~600 Severe rows, so recall has ~1.5-2pt of sampling noise
# - MIN_SEVERE_RECALL = 0.0 disables the absolute floor until you set one
MAX_SEVERE_RECALL_DROP = 0.02
MIN_SEVERE_RECALL = 0.0


def decide_promotion(
    *,
    challenger_f1: float,
    challenger_severe_recall: float,
    challenger_latency: float,
    champion_f1: float | None = None,
    champion_severe_recall: float | None = None,
    latency_threshold: float = LATENCY_THRESHOLD,
    min_severe_recall: float = MIN_SEVERE_RECALL,
    max_severe_recall_drop: float = MAX_SEVERE_RECALL_DROP,
) -> tuple[str, str]:
    """
    Return (decision, reason) where decision is one of
    "reject" | "promote_first" | "shadow".

    A champion_f1 of None means there is no champion (first deployment).
    Safety checks (latency, Severe recall) run before the F1 comparison, so a
    challenger can't be promoted on macro F1 alone.
    """
    is_first_deployment = champion_f1 is None

    if challenger_latency > latency_threshold:
        return (
            "reject",
            (
                f"Latency {challenger_latency * 1000:.2f}ms exceeds "
                f"{latency_threshold * 1000:.2f}ms budget"
            ),
        )

    if challenger_severe_recall < min_severe_recall:
        return (
            "reject",
            (
                f"Severe recall {challenger_severe_recall:.3f} below "
                f"floor {min_severe_recall:.2f}"
            ),
        )

    if is_first_deployment:
        return "promote_first", "No champion currently deployed"

    if (
        champion_severe_recall is not None
        and challenger_severe_recall < champion_severe_recall - max_severe_recall_drop
    ):
        return (
            "reject",
            (
                f"Severe recall {challenger_severe_recall:.3f} dropped more than "
                f"{max_severe_recall_drop:.2f} below champion "
                f"{champion_severe_recall:.3f}"
            ),
        )

    if challenger_f1 > champion_f1:
        return (
            "shadow",
            f"Challenger f1 {challenger_f1:.4f} beats champion f1 {champion_f1:.4f}",
        )

    return (
        "reject",
        f"Challenger f1 {challenger_f1:.4f} did not beat champion f1 {champion_f1:.4f}",
    )
