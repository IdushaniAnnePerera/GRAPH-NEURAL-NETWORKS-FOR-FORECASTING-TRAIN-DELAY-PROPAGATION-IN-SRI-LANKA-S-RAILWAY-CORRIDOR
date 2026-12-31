"""Timetable and daily reports."""
import pytest

from ops import OpsError

DATE = "2026-12-31"           # a Thursday after the recorded data


def _running(ops):
    return [t for t in ops.live(DATE)["trains"] if t["runs"]]


def test_awaiting_until_s1(ops):
    tr = _running(ops)
    assert tr and not any(t["has_forecast"] for t in tr)
    t = tr[0]
    ops.set_s1(t["train_id"], DATE, 3)
    t2 = next(x for x in ops.live(DATE)["trains"] if x["train_id"] == t["train_id"])
    assert t2["has_forecast"] and t2["s1"] == 3 and t2["reported"] == 1
    assert t2["stops"][0]["source"] == "reported" and t2["stops"][-1]["source"] == "S1 model"
    assert t2["last_reported_at"] == "Colombo Fort"


def test_delay_range(ops):
    tid = _running(ops)[0]["train_id"]
    ops.set_s1(tid, DATE, -5)
    with pytest.raises(OpsError):
        ops.set_s1(tid, DATE, -5.5)
    with pytest.raises(OpsError):
        ops.set_s1(tid, DATE, 181)


def test_update_rules(ops):
    t = next(x for x in _running(ops) if 15 in x["main_stops"])
    tid = t["train_id"]
    with pytest.raises(OpsError, match="Colombo Fort"):
        ops.set_update(tid, DATE, 15, 4)               # S1 first
    ops.set_s1(tid, DATE, 2)
    with pytest.raises(OpsError, match="main stations"):
        ops.set_update(tid, DATE, 16, 4)
    ops.set_update(tid, DATE, 15, 9)
    x = next(y for y in ops.live(DATE)["trains"] if y["train_id"] == tid)
    assert x["live_update"] and x["last_reported"] == 9 and x["last_reported_seq"] == 15
    assert all(s["source"] == "live model" for s in x["stops"] if s["seq"] > 15)
    ops.set_update(tid, DATE, 15, None)
    x = next(y for y in ops.live(DATE)["trains"] if y["train_id"] == tid)
    assert not x["live_update"]
    # a train that does not stop at a main station cannot report there
    no = next((s for s in ops.main_stops if s not in t["main_stops"]), None)
    if no:
        with pytest.raises(OpsError, match="does not stop"):
            ops.set_update(tid, DATE, no, 4)


def test_edit_day_changes_forecast(ops):
    t = next(x for x in _running(ops) if x["n_stops"] > 8)
    tid = t["train_id"]
    ops.set_s1(tid, DATE, 5)
    before = next(x for x in ops.live(DATE)["trains"] if x["train_id"] == tid)
    stops = [dict(seq=s["seq"], arr=s["arr"], dep=s["dep"]) for s in t["stops"]]
    del stops[1:len(stops) // 2]                       # skip a block of stations today
    ops.update_train(tid, dict(scope="day", stops=stops), DATE)
    after = next(x for x in ops.live(DATE)["trains"] if x["train_id"] == tid)
    assert after["changed_today"] and after["n_stops"] == len(stops) and after["has_forecast"]
    assert after["predicted_final"] != before["predicted_final"]
    ops.reset_train(tid, DATE)
    assert not next(x for x in ops.live(DATE)["trains"] if x["train_id"] == tid)["changed_today"]


def test_add_train_and_validation(ops):
    draft = ops.draft("express", "18:40", [1, 2, 9, 15, 20, 26, 34, 38])
    ops.add_train(dict(train_no="9001", type="express", days=[], today_only=True,
                       stops=[dict(seq=s["seq"], arr=s["arr"], dep=s["dep"]) for s in draft]), DATE)
    ops.set_s1("9001", DATE, 4)
    t = next(x for x in ops.live(DATE)["trains"] if x["train_id"] == "9001")
    assert t["runs"] and t["custom"] and t["has_forecast"] and t["n_stops"] == 8
    with pytest.raises(OpsError, match="already exists"):
        ops.add_train(dict(train_no="9001", type="slow", stops=[]), DATE)
    with pytest.raises(OpsError, match="14:50"):
        ops.add_train(dict(train_no="9002", type="slow",
                           stops=ops.draft("slow", "21:00", [1, 2, 3, 4])), DATE)
    with pytest.raises(OpsError, match="Colombo Fort"):
        ops.add_train(dict(train_no="9003", type="slow",
                           stops=ops.draft("slow", "17:00", [2, 3, 4, 5])), DATE)
    with pytest.raises(OpsError, match="at least 4"):
        ops.add_train(dict(train_no="9004", type="slow",
                           stops=ops.draft("slow", "17:00", [1, 2, 3])), DATE)
    ops.delete_train("9001")
    assert "9001" not in {x["train_id"] for x in ops.live(DATE)["trains"]}


def test_run_off_drops_reports_and_clear(ops):
    tid = _running(ops)[0]["train_id"]
    ops.set_s1(tid, DATE, 3)
    ops.set_run(tid, DATE, False)
    t = next(x for x in ops.live(DATE)["trains"] if x["train_id"] == tid)
    assert not t["runs"] and t["s1"] is None
    ops.set_run(tid, DATE, True)
    ops.set_s1(tid, DATE, 3)
    ops.clear_reports(DATE)
    assert not any(x["has_forecast"] for x in ops.live(DATE)["trains"])


def test_base_timetable_from_bundle(fc):
    b = fc.base_timetable()
    assert "1162" in b and b["1162"]["stops"][0]["seq"] == 1
    assert all(len(t["days"]) <= 7 for t in b.values())
