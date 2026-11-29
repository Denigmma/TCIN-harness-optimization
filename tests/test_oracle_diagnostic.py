"""Guard outcome blinding and the zero-gain tie rule in the simulator diagnostic."""

from testing.bench.oracle_diagnostic import state_decisions


def test_fold_does_not_use_its_own_outcome_and_prefers_silence_on_ties():
    rows = list(state_decisions([[False, True, True], [True, True, False]]))
    assert [row["heldout_selected_arm"] for row in rows] == [0, 0, 1]
    assert [row["leave_one_seed_out"] for row in rows] == [False, True, False]
    assert all(row["prescient_seed"] for row in rows)
    assert sum(row["best_same_seeds"] for row in rows) == 2
