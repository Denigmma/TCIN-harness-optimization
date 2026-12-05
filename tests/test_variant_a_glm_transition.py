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
