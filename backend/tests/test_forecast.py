"""Step 2 checks: the adapter reproduces the bundle and the thesis numbers."""
import math

import numpy as np
import pytest

DAY = "2026-07-20"


def _bundle_trains(fc, date):
    """A recorded day as LivePredictor inputs (bundle timetable, real S1 delays)."""
    return fc._recorded_trains(fc._day(date))


def _as_plan_input(fc, trains):
    """Same trains as Forecaster.plan input, stops taken from the bundle timetable."""
    out, reports = [], {}
    for t in trains:
        g = fc.P.timetable[t["train_no"]]
        stops = [dict(seq=int(r.stop_sequence), station=r.station, dep_min=int(r.sched_departure_min))
                 for r in g.itertuples()]
        out.append(dict(id=t["train_no"], type=g.train_type.iloc[0], stops=stops))
        reports[t["train_no"]] = {"s1": t["s1_delay"], "updates": dict(t.get("updates") or {})}
    return out, reports


def test_no_report_equals_predict_train(fc):
    trains = _bundle_trains(fc, DAY)
    plan_in, reports = _as_plan_input(fc, trains)
    got = fc.plan(DAY, plan_in[::-1], reports)          # order given must not matter
    assert set(got) == {t["train_no"] for t in trains}
    for i, t in enumerate(trains):
        want = fc.P.predict_train(DAY, trains, i)
        g = got[t["train_no"]]
        for r in want.itertuples():
            f, band, src = g[int(r.stop_sequence)]
            assert f == pytest.approx(r.pred_delay)
            assert src == ("reported" if r.stop_sequence == 1 else "S1 model")
            if r.stop_sequence > 1:
                assert band == pytest.approx(fc.band_s1[int(r.stop_sequence)])


def test_acceptance_replay_test_days(fc):
    """Replaying the 15 test days with real S1 delays gives S1-only MAE ~ 6.61."""
    test_days = sorted({d["date"] for d in fc.day_index() if d["split"] == "test"})
    assert len(test_days) == 15 and test_days[0] == "2026-07-17" and test_days[-1] == "2026-07-31"
    err, cf = [], []
    for d in test_days:
        for s in fc.services(d):
            res = fc.replay(s["train_id"], d)
            for x in res["stops"]:
                if x["seq"] > 1 and x["actual"] is not None:
                    err.append(abs(x["forecast"] - x["actual"]))
                    cf.append(abs(x["carry"] - x["actual"]))
    mae = float(np.mean(err))
    print(f"test MAE {mae:.3f} over {len(err)} stops, carry-forward {np.mean(cf):.3f}")
    assert len(err) == 1940
    assert mae == pytest.approx(6.61, abs=0.01)
    assert float(np.mean(cf)) == pytest.approx(8.66, abs=0.01)


def test_main_station_report_uses_live_model(fc):
    trains = _bundle_trains(fc, DAY)
    i = next(k for k, t in enumerate(trains) if 15 in set(fc.P.timetable[t["train_no"]].stop_sequence))
    trains[i]["updates"] = {15: 12.0}
    plan_in, reports = _as_plan_input(fc, trains)
    got = fc.plan(DAY, plan_in, reports)[trains[i]["train_no"]]
    want = fc.P.predict_train_live(DAY, trains, i)
    s1 = fc.P.predict_train(DAY, trains, i)
    s1 = dict(zip(s1.stop_sequence, s1.pred_delay))
    for r in want.itertuples():
        k = int(r.stop_sequence)
        f, band, src = got[k]
        if k == 1:
            assert (f, src) == (trains[i]["s1_delay"], "reported")
        elif k < 15:
            assert src == "passed" and f == pytest.approx(s1[k])   # S1 estimate for passed stops
        elif k == 15:
            assert (f, src, band) == (12.0, "reported", None)
        else:
            assert src == "live model" and f == pytest.approx(r.pred_delay)
            assert band == pytest.approx(fc.band(k, True))
    # the live forecast differs from the S1-only one after the report
    assert any(abs(got[k][0] - s1[k]) > 0.05 for k in got if k > 15)


def test_causal_later_train_does_not_move_earlier(fc):
    trains = _bundle_trains(fc, DAY)
    plan_in, reports = _as_plan_input(fc, trains)
    a = fc.plan(DAY, plan_in, reports)
    last = trains[-1]["train_no"]
    reports[last] = {"s1": 60.0, "updates": {}}
    b = fc.plan(DAY, plan_in, reports)
    for t in trains[:-1]:
        assert a[t["train_no"]] == b[t["train_no"]]
    assert a[last] != b[last]


def test_replay_with_main_station(fc):
    s = next(x for x in fc.services(DAY) if 20 in x["main_stops"])
    r = fc.replay(s["train_id"], DAY, stop=20)
    assert r["update_stop"] == 20 and r["n"] > 0
    assert all(x["source"] == "live model" for x in r["stops"] if x["seq"] > 20)
    assert r["s1_mae"] is not None and r["cf_mae"] is not None
    with pytest.raises(ValueError):
        fc.replay(s["train_id"], DAY, stop=16)


def test_manual_forecast(fc):
    s = fc.services(DAY)[0]
    r = fc.forecast(s["train_id"], DAY, 10)
    assert r["stops"][0]["forecast"] == 10 and r["stops"][0]["source"] == "reported"
    r2 = fc.forecast(s["train_id"], DAY, -5)
    assert r2["stops"][-1]["forecast"] < r["stops"][-1]["forecast"]
    with pytest.raises(ValueError):
        fc.forecast(s["train_id"], DAY, -6)


def test_info_and_history(fc):
    i = fc.info()
    assert i["architecture"] == "GATV2 + GRU" and i["gnn_layers"] == 2 and i["hidden"] == 64
    assert i["val_mae"] == pytest.approx(4.652, abs=1e-3) and i["test_mae"] == pytest.approx(6.61)
    assert i["live"]["seed"] == 4 and i["live"]["val_mae"] == pytest.approx(3.233, abs=1e-3)
    assert i["live"]["test_mae"] == pytest.approx(4.66, abs=0.01)
    assert i["parameters"] > 0 and i["live"]["parameters"] > 0
    h = fc.history()
    assert len(h["runs"]) > 500 and h["hotspots"] and len(h["band"]) == 37
    assert len(fc.route()) == 38 and fc.route()[0]["minutes"] == 0


def test_missing_bundle_files_named(tmp_path):
    from forecast import Forecaster
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError) as e:
        Forecaster(tmp_path)
    assert "model.pt" in str(e.value) and "live_model.pt" in str(e.value)
