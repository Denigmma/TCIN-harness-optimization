"""Check the denominators used in the paired report's timing table."""

from scripts.plot_variant_a import _timings


def test_timing_table_uses_complete_prefix_and_distinct_denominators():
    """Partial observations and missing intervals must never expand the sample."""
    group = {
        "predictor_seconds": {"n": 4, "p50": 0.5, "p95": 1.0},
        "enqueue_to_visible_seconds": {"n": 2, "p50": 3.0, "p95": 4.0},
        "enqueue_to_claim_seconds": {"n": 0, "p50": None, "p95": None},
    }
    schedule = {
        "state_origins_by_platform": {"mps": group},
        "wave_active_plus_park_episode_seconds": {"n": 1, "p50": 6.0, "p95": 6.0},
    }
    report = {
        "prefix_observed": {"scheduling": schedule},
        "ordinary_observed": {
            "scheduling": {"state_origins_by_platform": {"other": group}}
        },
    }
    table = "\n".join(_timings(report))
    assert "MPS · Расчёт TCIN | 4 | 0.500 | 1.000" in table
    assert "доступности результата | 2 | 3.000 | 4.000" in table
    assert "Работа и паузы за эпизод | 1 | 6.000 | 6.000" in table
    assert "До начала обработки" not in table
    assert "OTHER" not in table
    assert _timings({}) == []
