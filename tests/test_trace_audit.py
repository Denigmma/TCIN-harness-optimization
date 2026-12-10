"""Offline regression tests for the publication tables and grading conventions."""

import numpy as np
import pandas as pd
import pytest

from scripts.trace_audit.analysis import ARMS, KEY, TAB, interval, read
from scripts.trace_audit.extract import win
from scripts.trace_audit.judges import agreement, winner
from scripts.trace_audit.mechanisms import follows


def test_winsorization_preserves_denominator_and_rejects_invalid_times():
    assert win([1, 2, 3, 100], 0.25) == pytest.approx((1.75 + 2 + 3 + 27.25) / 4)
    for invalid in [[], [1, np.nan], [-1]]:
        with pytest.raises(ValueError):
            win(invalid)


def test_next_decision_cannot_come_from_a_later_turn():
    path = {
        "events": [
            [1, "desk_read_file", None],
            [1, "decision", ["a", "b"]],
            [2, "decision", ["a"]],
        ]
    }
    assert follows(path, 1, "b") == 1
    assert follows(path, 1, "c") == 0
    assert follows(path, 2, "a") == 0
    assert follows(path, 3, "a") == 0


def test_reader_orientation_and_chance_agreement():
    assert winner("L", 0) == winner("R", 1) == "advised"
    assert winner("L", 1) == winner("R", 0) == "control"
    assert winner("T", 0) == "T"
    assert agreement(list("LRLT"), list("LRLT"))["kappa"] == 1
    assert agreement(["T"], ["T"])["kappa"] is None


def test_final_panel_is_balanced_and_retries_replace_rows_once():
    a = read("episode_metrics", TAB)
    assert a.uid.is_unique and len(a) == 11520
    assert not a.duplicated(KEY + ["condition"]).any()
    assert a.groupby(KEY).condition.nunique().eq(4).all()
    assert a.groupby("condition").strict.sum().loc[ARMS].tolist() == [
        567,
        568,
        551,
        603,
    ]
    r = a[a.replaced == 1]
    assert len(r) == 275 and r.complete.all() and r.strict.sum() == 40
    assert (a.strict <= a.complete).all() and (a.consensus >= a.strict).all()
    assert a.groupby("condition").all_complete.sum().eq(1921).all()
    assert a.tools.sum() == 60539 and a.calls.sum() == 68304 and a.turns.sum() == 21626


def test_paired_contrast_preserves_clusters_and_reused_controls():
    p = read("pair_metrics", TAB)
    assert len(p) == 8640 and p.groupby("baseline").size().eq(3).all()
    g = p[p.condition == ARMS[-1]]
    assert ((g.delta == 1).sum(), (g.delta == -1).sum()) == (120, 84)
    bounds = interval(pd.Series(g.delta.to_numpy(), index=g.family))
    assert np.round(bounds, 2).tolist() == [-0.38, 3.19]
    assert g.groupby("population").delta.sum().to_dict() == {"Qwen": 40, "other": -4}


def test_published_event_counts_match_the_selected_episodes():
    a = read("episode_metrics", TAB).set_index("uid")
    for key in ["turn", "tool"]:
        events = read(key + "_metrics", TAB)
        n = events.groupby("uid").size().reindex(a.index, fill_value=0)
        assert n.eq(a[key + "s"]).all()


def test_content_relaxations_retain_all_strict_passes():
    records = read("content_metrics", TAB)
    assert records.uid.is_unique and len(records) == 11520
    assert (records.content_pass >= records.strict).all()
    assert records.content_score.between(0, 1).all()
    assert records.content_score.eq(1).eq(records.content_pass.astype(bool)).all()
    assert records.groupby("condition").content_pass.sum().loc[ARMS].tolist() == [
        953,
        968,
        915,
        967,
    ]


def test_independent_reviews_cover_all_discordances():
    reviews = read("review_index", TAB.parent / "annotations")
    assert len(reviews) == 655 and reviews.id.is_unique
    assert reviews.discordant.sum() == 605
    assert (reviews.b != "").sum() == 131
    paired = read("pair_metrics", TAB)
    changed = paired[paired.delta != 0]
    assert set(changed.uid) == set(reviews.loc[reviews.discordant == 1, "treated"])
