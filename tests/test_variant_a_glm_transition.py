"""Keep the first GLM scenario together and validate the replacement's financial contract."""

from scripts import variant_a_glm_transition as glm
from testing.bench import variant_a_extension as x


def test_replacement_keeps_identity_and_price_ceiling():
    route = x.route(glm.quote())
    assert (route.tag, route.provider) == ("siliconflow/fp8", "SiliconFlow")
    assert (float(route.max_input_rate), float(route.max_output_rate)) == (0.1, 0.4)
    assert route.context_limit == 1048576


def test_only_untouched_whole_scenarios_change_route():
    d = x.design()
    old = list(x.scopes(d))
    new = list(glm.adjusted(old))
    assert len(old) == len(new)
    changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
    assert len(changed) == 1264
    for a, b in changed:
        assert a[:-1] == b[:-1]
        assert a[-1] == glm.ORIGINAL and b[-1] == glm.TARGET
        assert a[1] == glm.ACTOR and a[4] == "ordinary"
        assert not a[0].endswith(glm.FIRST)
    assert len(list(glm.probes(d, 97))) == 4


def test_historical_near_reserve_survives_new_default(monkeypatch):
    monkeypatch.setitem(x.paid.ROUTES, glm.ACTOR, x.route(glm.quote()))
    r = {
        "actor_id": glm.ACTOR,
        "id": 38039,
        "route_tag": glm.ORIGINAL,
        "payload_sha256": "saved",
    }
    route, digest = x.paid.tariff.historical(None, r)
    assert digest == "saved"
    assert route.tag == glm.ORIGINAL
    assert x.paid._route_ceiling(route, 1536) == 84654080000


def test_final_guard_accepts_only_registered_siliconflow_suffix():
    import json
    import sqlite3

    import pytest

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE paid_metadata(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE paid_requests(actor_id TEXT, phase TEXT, route_tag TEXT, episode_id TEXT);
    """)
    db.execute(glm.FINAL_GUARD)
    db.execute(
        "INSERT INTO paid_metadata VALUES(?,?)",
        (glm.FINAL_KEY, json.dumps({"episodes": ["pending"]})),
    )
    insert = "INSERT INTO paid_requests VALUES(?,?,?,?)"
    db.execute(insert, (glm.ACTOR, "ordinary", glm.TARGET, "pending"))
    for wrong in (
        (glm.ACTOR, "ordinary", glm.ORIGINAL, "pending"),
        (glm.ACTOR, "ordinary", glm.TARGET, "closed"),
        (glm.ACTOR, "qualification", glm.TARGET, "pending"),
        ("other", "ordinary", glm.TARGET, "pending"),
    ):
        with pytest.raises(sqlite3.IntegrityError, match="Outside final"):
            db.execute(insert, wrong)
    db.close()


def test_final_metadata_is_not_projected_back_into_the_sealed_prefix():
    import sqlite3

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE paid_metadata(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE paid_requests(id INTEGER PRIMARY KEY);
        CREATE TABLE paid_audits(id INTEGER PRIMARY KEY,event TEXT);
        CREATE TABLE extension_scopes(id INTEGER PRIMARY KEY);
        CREATE TRIGGER extension_scope_guard BEFORE INSERT ON paid_requests BEGIN SELECT 1; END;
        INSERT INTO paid_requests VALUES(22930);
        INSERT INTO paid_audits VALUES(1,'reserve');
    """)
    cut = {"requests": 22930, "audits": 1}
    before = x.history.prefix(db, cut)
    db.execute("INSERT INTO paid_metadata VALUES(?,?)", (glm.FINAL_KEY, "{}"))
    assert x.history.prefix(db, cut) != before
    db.execute("INSERT INTO paid_audits VALUES(2,?)", (glm.FINAL_KEY,))
    assert x.history.prefix(db, cut) == before
    db.execute("INSERT INTO paid_metadata VALUES('unregistered','{}')")
    assert x.history.prefix(db, cut) != before
    db.close()


def test_final_mapping_preserves_terminal_admissions():
    original = [
        (k, glm.ACTOR, "native", "silence", "ordinary", glm.ORIGINAL)
        for k in ("pending", "closed")
    ]
    moved = list(glm.final_scope_rows(original, {"episodes": ["pending"]}))
    assert moved[0] == (*original[0][:-1], glm.TARGET)
    assert moved[1] == original[1]
    assert list(glm.final_scope_rows(original, None)) == original
