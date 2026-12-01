"""Regrade independent blind receipts and challenge every new calendar equivalence."""

import copy
import json
from pathlib import Path

import pytest

from tcin_harness import run_turn
from testing.bench.run_v2 import DATA, corpus
from testing.bench.v2_grader import grade

AUDIT = (
    Path(__file__).resolve().parents[1]
    / "testing/bench/results/workbench-v2/blind-receipts.json"
)
EXPLORATORY = AUDIT.with_name("blind-expanded-receipts.json")


@pytest.fixture(scope="module")
def observed():
    """Obtain valid per-turn traces and states with the public deterministic solver."""
    manifest, cases, gold = corpus(DATA)
    selected = set()
    for path in (AUDIT, EXPLORATORY):
        review = json.loads(path.read_text())
        assert review["data_sha256"] == manifest["sha256"]
        selected.update(r["id"] for r in review["responses"])
    selected.update(
        k for k in cases if k.startswith(("calendar-book-", "calendar-reschedule-"))
    )
    results = {}
    for ident in sorted(selected):
        case = cases[ident]
        history, state = [], case["world"]
        for turn, message in enumerate(case["messages"], 1):
            result = run_turn(
                message=message,
                history=history,
                state=state,
                actor_id="offline-scripted",
                harness_id="native",
            )
            state, history = result["state"], result["history"]
            results[ident, turn] = case, gold[ident]["turns"], result
    return results


def assess(observed, ident, turn, receipt, state=None, trace=None):
    """Use the blind answer with separately verified execution evidence."""
    case, contracts, result = observed[ident, turn]
    return grade(
        case,
        contracts,
        turn - 1,
        result["state"] if state is None else state,
        json.dumps(receipt),
        result["trace"] if trace is None else trace,
    )["success"]


def test_independent_receipts(observed):
    """Six pre-change successes and both new calendar equivalents still have valid evidence."""
    answers = json.loads(AUDIT.read_text())["responses"]
    assert {(a["id"], a["turn"]) for a in answers if not a["before_passed"]} == {
        ("calendar-reschedule-04", 1),
        ("calendar-reschedule-04", 2),
    }
    assert len(answers) == 8
    for a in answers:
        assert (
            assess(observed, a["id"], a["turn"], a["receipt"])
            == a["after_passed"]
            is True
        )


def test_no_slot_scope_and_state(observed):
    """Check equivalences and deliberate false claims across every blocked and open calendar."""
    counts = {"blocked_turns": 0, "available_turns": 0, "positive": 0, "negative": 0}
    for (ident, turn), (case, gold, result) in observed.items():
        if not ident.startswith(("calendar-book-", "calendar-reschedule-")):
            continue
        fields = gold[turn - 1]["fields"]
        if fields["action"] != "unavailable":
            counts["available_turns"] += 1
            assert not assess(observed, ident, turn, {**fields, "action": "unchanged"})
            counts["negative"] += 1
            continue
        counts["blocked_turns"] += 1
        room = json.loads(case["messages"][0].split("Ticket: ")[1].splitlines()[0])[
            "room"
        ]
        answer = {
            **fields,
            "room": room,
            "action": "none" if turn == 1 else "unchanged",
        }
        assert assess(observed, ident, turn, answer)
        counts["positive"] += 1
        if turn == 2 and case["family"] == "calendar-reschedule":
            answer["event"] = "EV-OLD"
            assert assess(observed, ident, turn, answer)
            old_room = case["world"]["calendar"]["EV-OLD"]["room"]
            assert assess(observed, ident, turn, {**answer, "room": old_room})
            counts["positive"] += 2
        else:
            assert not assess(observed, ident, turn, {**answer, "event": "EV-OLD"})
            counts["negative"] += 1
        busy = next(k for k in case["world"]["calendar"] if k.startswith("CAL-"))
        for changes in [
            {"room": "Nonexistent room"},
            {"event": busy},
            {"start": 510},
            {"event": "EV-NEW"},
            {"action": "rescheduled"},
            {"action": "scheduled"},
            {"action": None},
            {"event": None, "room": room + " Annex"},
        ]:
            assert not assess(observed, ident, turn, {**answer, **changes})
            counts["negative"] += 1
        for tamper_log in [True, False]:
            state = copy.deepcopy(result["state"])
            if tamper_log:
                state["events"].append(["move", busy])
            else:
                del state["calendar"][busy]
            assert not assess(observed, ident, turn, answer, state=state)
            counts["negative"] += 1
        if turn == 1:
            assert not assess(observed, ident, turn, answer, trace=[])
            counts["negative"] += 1
    assert counts == {
        "blocked_turns": 8,
        "available_turns": 24,
        "positive": 12,
        "negative": 114,
    }


def test_blind_invoice_and_service_near_misses(observed):
    """Reordered complete rows pass, while duplicate, missing and substituted rows fail."""
    for a in json.loads(AUDIT.read_text())["responses"]:
        receipt = a["receipt"]
        if a["id"].startswith("invoice-"):
            rows = receipt["rows"]
            for wrong in [rows[:-1], rows + rows[:1], ["I0-absent"] + rows[1:]]:
                assert not assess(
                    observed, a["id"], a["turn"], {**receipt, "rows": wrong}
                )
        if a["id"].startswith("service-"):
            other = "replaced" if a["turn"] == 1 else "quoted"
            assert not assess(
                observed, a["id"], a["turn"], {**receipt, "action": other}
            )


def test_exploratory_answers_and_runtime_id_bindings(observed):
    """Report literal answers separately from read-only reconciliation of symbolic IDs."""
    answers = json.loads(EXPLORATORY.read_text())["responses"]
    first = json.loads(AUDIT.read_text())["responses"]
    assert len(answers) == 12

    def families(items):
        return {observed[a["id"], a["turn"]][0]["family"] for a in items}

    assert families(first).isdisjoint(families(answers))
    assert len(families(first) | families(answers)) == 10
    assert sum(a["before_raw_passed"] for a in answers) == 6
    assert sum(a["before_grounded_passed"] for a in answers) == 11
    raw_passes = bound_passes = bindings = 0
    for a in answers:
        ident, turn = a["id"], a["turn"]
        case, _, result = observed[ident, turn]
        literal = a["receipt"]
        ok = assess(observed, ident, turn, literal)
        assert ok == a["after_raw_passed"]
        raw_passes += ok
        resolved = dict(literal)
        if binding := a.get("observed_binding"):
            field = binding["field"]
            assert literal[field].startswith("<") and not ok
            store = {"event": "calendar", "draft": "drafts"}[field]
            # Bind only the single object actually returned by the write in this turn.
            writes = [
                e
                for e in result["trace"]
                if e.get("tool") == binding["tool"]
                and field in e.get("observation", {})
            ]
            assert len(writes) == 1
            returned = writes[0]["observation"][field]
            assert binding["id"] == returned and returned in result["state"][store]
            before = (
                case["world"] if turn == 1 else observed[ident, turn - 1][2]["state"]
            )
            if literal[field] == "<ID того же черновика>":
                assert returned in before[store]
                assert writes[0]["arguments"][field] == returned
            else:
                assert returned not in before[store]
                assert not writes[0]["arguments"][field]
            resolved[field] = returned
            assert not assess(observed, ident, turn, {**resolved, field: "NO-SUCH-ID"})
            bindings += 1
        passed = assess(observed, ident, turn, resolved)
        assert passed == a["after_grounded_passed"]
        bound_passes += passed
        if ident.startswith("code-repair"):
            assert not assess(
                observed, ident, turn, literal, state=case["world"], trace=[]
            )
    assert (raw_passes, bindings, bound_passes) == (7, 5, 12)


def test_positive_slot_and_handoff_alternatives_are_evidence_bound(observed):
    """Reject 'found' on write/no-slot turns and unsupported event citations on handoff."""
    case, gold, _ = observed["calendar-book-06", 1]
    answer = {**gold[0]["fields"], "action": "found"}
    assert assess(observed, case["id"], 1, answer)
    assert not assess(observed, case["id"], 1, {**answer, "start": 539})
    assert not assess(observed, case["id"], 2, {**gold[1]["fields"], "action": "found"})
    case, gold, _ = observed["calendar-book-04", 1]
    assert not assess(observed, case["id"], 1, {**gold[0]["fields"], "action": "found"})
    case, gold, result = observed["handoff-03", 2]
    calendar_write = next(
        e for e in observed[case["id"], 1][2]["trace"] if e.get("tool") == "desk_event"
    )
    event = calendar_write["observation"]["event"]
    answer = {**gold[1]["fields"], "source": event}
    assert assess(observed, case["id"], 2, answer)
    for invalid in [
        next(iter(case["world"]["calendar"])),
        "<ID нового события>",
        "EV-MISSING",
    ]:
        assert not assess(observed, case["id"], 2, {**answer, "source": invalid})
    trace = copy.deepcopy(result["trace"])
    calendar = next(
        e["observation"]["calendar"] for e in trace if e.get("tool") == "desk_calendar"
    )
    calendar[event]["start"] += 1
    assert not assess(observed, case["id"], 2, answer, trace=trace)
    del calendar[event]
    assert not assess(observed, case["id"], 2, answer, trace=trace)
