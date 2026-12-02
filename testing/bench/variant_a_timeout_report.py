"""Sensitivity of both-turn task success to undelivered provider timeouts."""


def affected_turns(rows):
    """Return the earliest documented timeout turn in each ordinary episode."""
    episodes = {}
    for row in rows:
        if row["phase"] != "ordinary" or not (
            row.get("first_attempt_infrastructure_failure")
            or row["status"] == "quarantined_undelivered_504"
        ):
            continue
        case = row["episode_id"].rsplit("/", 1)[-1]
        key = (row["actor_id"], row["harness_id"], row["condition"], case)
        turn = row["turn"]
        if turn not in (1, 2):
            raise ValueError("A timeout must belong to a registered user turn")
        episodes[key] = min(episodes.get(key, turn), turn)
    return episodes


def sensitivity(cases, cells, verdicts, receipts, timed_out, *, ledger_present):
    """Compare delivered outcomes, service failure and bounds on unavailable answers."""
    summary = {}
    totals = []
    for label, cell in zip(("control", "treatment"), cells, strict=True):
        affected = unknown = delivered = first_service = 0
        for case in cases:
            key = (*cell, case)
            passed = int(verdicts[key])
            delivered += passed
            timeout_turn = timed_out.get(key)
            if timeout_turn is None:
                first_service += passed
                continue
            affected += 1
            earlier_grades = receipts[key]["completed_grades"][: timeout_turn - 1]
            unknown += False not in earlier_grades
        summary[label] = {
            "delivered_successes": delivered,
            "affected_episodes": affected if ledger_present else None,
            "unknown_first_answer_outcomes": unknown if ledger_present else None,
            "successes_counting_undelivered_as_failed": (
                first_service if ledger_present else None
            ),
        }
        totals.append((first_service, first_service + unknown))
    count = len(cases)
    available = bool(count and ledger_present)
    control, treatment = totals
    return {
        "paired": count,
        **summary,
        "affected_unique_cases": (
            sum(any((*cell, case) in timed_out for cell in cells) for case in cases)
            if ledger_present
            else None
        ),
        "delta_counting_undelivered_as_failed": (
            (treatment[0] - control[0]) / count if available else None
        ),
        "unknown_first_answer_delta_bounds": (
            [(treatment[0] - control[1]) / count, (treatment[1] - control[0]) / count]
            if available
            else None
        ),
    }


def markdown(contrasts, observed, ledger_present):
    """Show the whole-study incident count and only affected complete-prefix contrasts."""
    if not ledger_present:
        return []
    lines = [
        "",
        "## Undelivered provider timeouts",
        "",
        f"Ordinary episodes with a documented undelivered 504 across all blocks: {observed}.",
    ]
    affected = [
        r for r in contrasts if r["timeout_sensitivity"]["affected_unique_cases"]
    ]
    if not affected:
        return lines
    lines.extend(
        [
            "",
            (
                "The service contrast scores an episode with an undelivered 504 as failed. "
                "The bounds cover both possible grades of the missing first answer when an earlier "
                "turn has not already failed. These are identification bounds."
            ),
            "",
            "| Actor | Harness | Advisor | Affected control / advised | Service Δ, pp | First-answer Δ bounds, pp |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for r in affected:
        s = r["timeout_sensitivity"]
        lo, hi = s["unknown_first_answer_delta_bounds"]
        lines.append(
            f"| {r['actor']} | {r['harness']} | {r['condition']} | "
            f"{s['control']['affected_episodes']} / {s['treatment']['affected_episodes']} | "
            f"{100 * s['delta_counting_undelivered_as_failed']:+.1f} | "
            f"[{100 * lo:+.1f}, {100 * hi:+.1f}] |"
        )
    return lines
