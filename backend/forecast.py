"""Forecast adapter around the Notebook 17 bundle (bundle/live_predictor.py).

The bundle's LivePredictor does all feature building, scaling and inference;
this module only feeds it and shapes its output for the web app:

    S1-only model    a train's forecast once its Colombo Fort (S1) departure
                     delay is known
    live model       after the train reports its actual delay at a main
                     station (S9, S15, S20, S26, S34), for the stops after it

Forecasts are causal: a train only sees trains that left Colombo Fort before
it (their S1 delays and main-station reports).

The uncertainty band is the measured test error per station
(bundle/station_mae.csv): s1_test_mae, or live_test_mae after a report.
"""
from __future__ import annotations

import json
import math
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("delay_predictor.py", "live_predictor.py", "model.pt", "config.json",
            "live_model.pt", "live_config.json", "timetable.csv", "stations.csv",
            "hist_station_hour.csv", "hist_station.csv", "station_mae.csv",
            "recorded_data.csv", "journeys.csv")
DELAY_RANGE = (-5.0, 180.0)


def _hm(m: float) -> str:
    m = int(round(m)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def _num(v, nd=1):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


class Forecaster:
    def __init__(self, bundle: str | Path):
        b = Path(bundle)
        missing = [f for f in REQUIRED if not (b / f).exists()]
        if missing:
            raise FileNotFoundError(f"bundle at {b} is missing: {', '.join(missing)}. "
                                    "Copy the Notebook 17 export (17_system_bundle) into bundle/.")
        if str(b) not in sys.path:
            sys.path.insert(0, str(b))
        from live_predictor import LivePredictor  # noqa: E402  (bundle code)

        self.dir = b
        self.P = LivePredictor(str(b))
        self.lock = threading.Lock()
        self.main_stops = [int(k) for k in self.P.main_stops]

        self.rec = pd.read_csv(b / "recorded_data.csv", dtype={"train_no": str, "train_id": str})
        self.rec["record_date"] = self.rec.record_date.astype(str)
        self.rec = self.rec.sort_values(["record_date", "journey", "stop_sequence"]).reset_index(drop=True)
        self.split = pd.read_csv(b / "journeys.csv").set_index("journey").split.to_dict()
        self.stations = pd.read_csv(b / "stations.csv")
        self.station_name = dict(zip(self.stations.stop_sequence.astype(int), self.stations.station))
        mae = pd.read_csv(b / "station_mae.csv").set_index("stop_sequence")
        self.band_s1 = {int(k): (None if pd.isna(v) else float(v)) for k, v in mae.s1_test_mae.items()}
        self.band_live = {int(k): (None if pd.isna(v) else float(v)) for k, v in mae.live_test_mae.items()}
        self._cache: dict = {}

    # ------------------------------------------------------------ helpers
    def band(self, seq: int, live: bool) -> float | None:
        v = self.band_live.get(seq) if live else None
        return v if v is not None else self.band_s1.get(seq)

    @contextmanager
    def _timetable(self, tt: dict | None):
        """Run the predictor with the given {key: stops DataFrame}, then restore
        the bundle's recorded timetable. Holds the lock for the whole call."""
        with self.lock:
            if tt is None:
                yield
                return
            saved = self.P.timetable
            self.P.timetable = tt
            try:
                yield
            finally:
                self.P.timetable = saved

    @staticmethod
    def _stops_frame(stops, type_):
        return pd.DataFrame(dict(
            stop_sequence=[int(s["seq"]) for s in stops],
            station=[s["station"] for s in stops],
            sched_departure_min=[int(s["dep_min"]) for s in stops],
            train_type=type_)).sort_values("stop_sequence").reset_index(drop=True)

    def _rows(self, live_df, s1_df, updated: bool):
        """Per stop (forecast, band, source). Stops passed before the report keep
        the S1-model forecast as the best estimate (source 'passed')."""
        s1 = dict(zip(s1_df.stop_sequence, s1_df.pred_delay))
        out = {}
        for r in live_df.itertuples():
            k = int(r.stop_sequence)
            src = r.source
            if src == "passed":
                out[k] = (_num(s1.get(k)), _num(self.band(k, False), 2), "passed")
            elif src == "reported":
                out[k] = (_num(r.pred_delay), None, "reported")
            else:
                out[k] = (_num(r.pred_delay), _num(self.band(k, src == "live model"), 2), src)
        return out

    def _predict(self, date, trains, i):
        """(live-or-S1 frame, S1 frame) for train i."""
        s1 = self.P.predict_train(date, trains, i)
        if self.P.latest_update(trains[i]) is None:
            live = s1.copy()
            live["source"] = ["reported" if k == 1 else "S1 model" for k in live.stop_sequence]
        else:
            live = self.P.predict_train_live(date, trains, i)
        return live, s1

    # ------------------------------------------------------- live planning
    def plan(self, date, trains, reports):
        """Forecast a planned day.

        trains:  [{id, type, stops: [{seq, station, dep_min, ...}]}] (any order)
        reports: {id: {"s1": v, "updates": {stop: v}}}
        Returns {id: {seq: (forecast, band, source)}} for trains with an S1 delay.
        """
        have = []
        for t in trains:
            rep = reports.get(t["id"]) or {}
            if rep.get("s1") is None or len(t["stops"]) < 2 or int(t["stops"][0]["seq"]) != 1:
                continue
            s1 = float(rep["s1"])
            ups = {int(k): float(v) for k, v in (rep.get("updates") or {}).items()
                   if v is not None and int(k) in self.main_stops}
            have.append(dict(train_no=t["id"], s1_delay=s1,
                             s1_actual_min=float(t["stops"][0]["dep_min"]) + s1,
                             updates=ups, _t=t))
        if not have:
            return {}
        have.sort(key=lambda d: (d["s1_actual_min"], d["train_no"]))  # Colombo Fort departure order
        tt = {d["train_no"]: self._stops_frame(d["_t"]["stops"], d["_t"]["type"]) for d in have}
        trains_in = [{k: v for k, v in d.items() if k != "_t"} for d in have]
        out = {}
        with self._timetable(tt):
            for i, d in enumerate(trains_in):
                live, s1 = self._predict(date, trains_in, i)
                out[d["train_no"]] = self._rows(live, s1, bool(d["updates"]))
        return out

    # ------------------------------------------------------ recorded days
    def dates(self):
        return sorted(self.rec.record_date.unique().tolist())

    def _day(self, date):
        g = self.rec[self.rec.record_date == date]
        if not len(g):
            raise ValueError(f"no recorded data for {date}")
        return g

    def _recorded_trains(self, g):
        """The day's journeys as predictor inputs, in actual Colombo Fort departure order."""
        s1 = g[g.stop_sequence == 1].copy()
        s1["act"] = s1.sched_departure_min + s1.departure_delay
        s1 = s1.sort_values(["act", "train_no"])
        return [dict(train_no=r.train_no, s1_delay=float(r.departure_delay),
                     s1_actual_min=float(r.act), journey=r.journey, train_id=r.train_id)
                for r in s1.itertuples()]

    def day_index(self):
        """Every recorded date with its number of services and its split."""
        out = []
        for d, g in self.rec.groupby("record_date"):
            js = g.journey.unique()
            sp = {self.split.get(j, "?") for j in js}
            out.append(dict(date=d, trains=len(js), split=sp.pop() if len(sp) == 1 else "mixed"))
        return out

    def services(self, date):
        g = self.rec[self.rec.record_date == date]
        out = []
        for j, x in g.groupby("journey"):
            x = x.sort_values("stop_sequence")
            out.append(dict(train_id=str(x.train_id.iloc[0]), train_no=str(x.train_no.iloc[0]),
                            journey=j, type=str(x.train_type.iloc[0]), split=self.split.get(j),
                            stops=len(x), first_dep=_hm(x.sched_departure_min.iloc[0]),
                            first_dep_min=int(x.sched_departure_min.iloc[0]),
                            origin=str(x.station.iloc[0]), terminus=str(x.station.iloc[-1]),
                            main_stops=[int(k) for k in x.stop_sequence if int(k) in self.main_stops]))
        return sorted(out, key=lambda s: s["first_dep_min"])

    def _find(self, trains, train_id):
        for i, t in enumerate(trains):
            if train_id in (t["train_id"], t["train_no"]):
                return i
        raise ValueError(f"train {train_id} did not run on that day")

    def _score(self, stops, after):
        """MAE of the forecast and of carry-forward over valid stops after `after`."""
        ev = [s for s in stops if s["seq"] > after and s["actual"] is not None and s["forecast"] is not None]
        if not ev:
            return dict(n=0, mae=None, cf_mae=None, skill=None)
        mae = float(np.mean([abs(s["forecast"] - s["actual"]) for s in ev]))
        cf = float(np.mean([abs(s["carry"] - s["actual"]) for s in ev]))
        return dict(n=len(ev), mae=round(mae, 3), cf_mae=round(cf, 3),
                    skill=round(1 - mae / cf, 3) if cf > 0 else None)

    def _evaluate(self, date, g, trains, i, update_stop=None):
        t = trains[i]
        x = g[g.journey == t["journey"]].set_index("stop_sequence")
        with self._timetable(None):
            live, s1 = self._predict(date, trains, i)
        rows = self._rows(live, s1, update_stop is not None)
        s1map = dict(zip(s1.stop_sequence, s1.pred_delay))
        carry_from = update_stop or 1
        carry_val = t["updates"][update_stop] if update_stop else t["s1_delay"]
        stops = []
        for k, r in x.iterrows():
            fc, band, src = rows[int(k)]
            act = None if pd.isna(r.target_delay) else float(r.target_delay)
            stops.append(dict(
                seq=int(k), station=r.station, dep=_hm(r.sched_departure_min), dep_min=int(r.sched_departure_min),
                actual=act, observed=float(r.departure_delay), forecast=fc, band=band, source=src,
                s1_forecast=_num(s1map.get(k)),
                carry=(t["s1_delay"] if k < carry_from else carry_val)))
        return t, stops

    def replay(self, train_id, date, stop=None):
        """Real S1 delays of the day's trains (and, if `stop` is given, every train's
        real delay at that main station) -> forecast vs. the recorded delay."""
        g = self._day(date)
        trains = self._recorded_trains(g)
        i = self._find(trains, train_id)
        if stop is not None:
            stop = int(stop)
            if stop not in self.main_stops:
                raise ValueError("reports are only taken at main stations "
                                 + ", ".join(f"S{k}" for k in self.main_stops))
            for t in trains:
                r = g[(g.journey == t["journey"]) & (g.stop_sequence == stop)]
                t["updates"] = {stop: float(r.departure_delay.iloc[0])} if len(r) else {}
            if stop not in trains[i]["updates"]:
                raise ValueError(f"train {train_id} does not stop at {self.station_name[stop]}")
        t, stops = self._evaluate(date, g, trains, i, stop)
        after = stop or 1
        res = self._meta(t, g, date, stops)
        res.update(update_stop=stop, **self._score(stops, after))
        if stop:
            ev = [s for s in stops if s["seq"] > stop and s["actual"] is not None]
            res["s1_mae"] = round(float(np.mean([abs(s["s1_forecast"] - s["actual"]) for s in ev])), 3) if ev else None
        return res

    def forecast(self, train_id, date, s1_delay, update=None):
        """Manual what-if on a recorded day: this train's S1 delay (and optionally
        one main-station report) as entered; the other trains keep their real S1."""
        lo, hi = DELAY_RANGE
        if not lo <= float(s1_delay) <= hi:
            raise ValueError(f"S1 delay must be between {lo:g} and {hi:g} minutes")
        g = self._day(date)
        trains = self._recorded_trains(g)
        i = self._find(trains, train_id)
        t = trains[i]
        t["s1_delay"] = float(s1_delay)
        t["s1_actual_min"] = float(g[(g.journey == t["journey"]) & (g.stop_sequence == 1)]
                                   .sched_departure_min.iloc[0]) + float(s1_delay)
        trains.sort(key=lambda d: (d["s1_actual_min"], d["train_no"]))
        i = trains.index(t)
        stop = None
        if update:
            stop, val = int(update["stop"]), float(update["delay"])
            if stop not in self.main_stops:
                raise ValueError("reports are only taken at main stations")
            if not lo <= val <= hi:
                raise ValueError(f"delay must be between {lo:g} and {hi:g} minutes")
            if stop not in set(g[g.journey == t["journey"]].stop_sequence):
                raise ValueError(f"train {train_id} does not stop at {self.station_name[stop]}")
            t["updates"] = {stop: val}
        t2, stops = self._evaluate(date, g, trains, i, stop)
        res = self._meta(t2, g, date, stops)
        res.update(update_stop=stop, s1_delay=float(s1_delay))
        return res

    def _meta(self, t, g, date, stops):
        x = g[g.journey == t["journey"]]
        return dict(train_id=t["train_id"], train_no=t["train_no"], journey=t["journey"], date=date,
                    type=str(x.train_type.iloc[0]), split=self.split.get(t["journey"]),
                    s1_delay=t["s1_delay"], stops=stops)

    # ---------------------------------------------------------- aggregates
    def route(self):
        """Stations in line order with the typical running time from Colombo Fort
        (median over slow services that stop there); used to space the map."""
        if hasattr(self, "_route"):
            return self._route
        tt = self.P.timetable
        rel = {}
        for g in tt.values():
            if g.train_type.iloc[0] != "slow":
                continue
            t0 = g.sched_departure_min.iloc[0]
            for r in g.itertuples():
                rel.setdefault(int(r.stop_sequence), []).append(r.sched_departure_min - t0)
        seqs = sorted(self.station_name)
        known = {k: float(np.median(v)) for k, v in rel.items()}
        ks = sorted(known)
        mins = np.interp(seqs, ks, [known[k] for k in ks])
        self._route = [dict(seq=s, station=self.station_name[s], minutes=round(float(m), 1),
                            main=s in self.main_stops) for s, m in zip(seqs, mins)]
        return self._route

    def running_ratio(self):
        """Typical running time between two stops per train type, as a multiple of
        the all-stations route time; used to draft new timetables."""
        if hasattr(self, "_ratio"):
            return self._ratio
        rt = {r["seq"]: r["minutes"] for r in self.route()}
        ratios = {}
        for g in self.P.timetable.values():
            seq, dep = g.stop_sequence.to_numpy(), g.sched_departure_min.to_numpy()
            for a, b, da, db in zip(seq[:-1], seq[1:], dep[:-1], dep[1:]):
                base = rt[int(b)] - rt[int(a)]
                if base > 0:
                    ratios.setdefault(g.train_type.iloc[0], []).append((db - da) / base)
        self._ratio = {k: round(float(np.median(v)), 3) for k, v in ratios.items()}
        return self._ratio

    def base_timetable(self):
        """Each service (train_id) with its usual stops and run days. The usual
        pattern is the train number it ran under most often; a weekday is a run day
        when the service ran on at least half of the recorded dates for that weekday."""
        r = self.rec
        jr = r.drop_duplicates("journey")
        wd_all = pd.Series(pd.to_datetime(sorted(r.record_date.unique())).dayofweek).value_counts()
        out = {}
        for tid, x in jr.groupby("train_id"):
            no = x.train_no.value_counts().index[0]
            g = self.P.timetable[no]
            ran = pd.to_datetime(x.record_date).dt.dayofweek.value_counts()
            days = [i for i in range(7) if ran.get(i, 0) / wd_all.get(i, 1) >= 0.5]
            stops = [dict(seq=int(s.stop_sequence), station=str(s.station),
                          arr=_hm(s.sched_departure_min), dep=_hm(s.sched_departure_min))
                     for s in g.itertuples()]
            out[str(tid)] = dict(id=str(tid), train_no=str(no), type=str(g.train_type.iloc[0]),
                                 days=days, custom=False, stops=stops,
                                 record=[[int(ran.get(i, 0)), int(wd_all.get(i, 0))] for i in range(7)])
        return out

    def history(self):
        """Recorded outcomes: per-run final / mean / peak delay, delay hotspots,
        and the measured error per station (the band)."""
        if hasattr(self, "_hist"):
            return self._hist
        d = self.rec.dropna(subset=["target_delay"])
        runs = []
        for j, x in d.groupby("journey"):
            x = x.sort_values("stop_sequence")
            runs.append(dict(date=x.record_date.iloc[0], train_id=str(x.train_id.iloc[0]),
                             train_no=str(x.train_no.iloc[0]), type=str(x.train_type.iloc[0]),
                             final=round(float(x.target_delay.iloc[-1]), 1),
                             mean=round(float(x.target_delay.mean()), 2),
                             peak=round(float(x.target_delay.max()), 1),
                             s1=round(float(x.departure_delay.iloc[0]), 1)))
        x = self.rec.sort_values(["journey", "stop_sequence"])
        grp = x.groupby("journey")
        x = x.assign(prev_station=grp.station.shift(), gain=grp.target_delay.diff(),
                     hop=grp.stop_sequence.diff())
        seg = (x[x.hop == 1].dropna(subset=["gain", "prev_station"])
               .groupby(["prev_station", "station"]).gain.agg(["mean", "count"]).reset_index())
        seg = seg[seg["count"] >= 10].sort_values("mean", ascending=False).head(8)
        hotspots = [dict(segment=f"{r.prev_station} → {r.station}", gain=round(float(r["mean"]), 2),
                         runs=int(r["count"])) for _, r in seg.iterrows()]
        band = [dict(seq=k, station=self.station_name[k], s1=_num(self.band_s1.get(k), 2),
                     live=_num(self.band_live.get(k), 2)) for k in sorted(self.station_name) if k > 1]
        self._hist = dict(runs=runs, hotspots=hotspots, band=band, main_stops=self.main_stops)
        return self._hist

    def info(self):
        i, li = self.P.info, self.P.live_info
        c = i["config"]
        res = {r["Model"]: r for r in i.get("test_results", [])}
        final = next((r for k, r in res.items() if k.startswith("Final")), {})
        live_seed = next((r for r in li.get("seed_results", []) if r["seed"] == li.get("seed")), {})
        count = lambda m: int(sum(p.numel() for p in m.parameters()))
        return dict(
            architecture=f"{c['gnn_type'].upper()} + {c['rnn'].upper()}",
            gnn_layers=c["gnn_layers"], heads=2, hidden=c["hidden"], seed=i.get("seed"),
            val_mae=round(i["val_MAE"], 3), test_mae=_num(final.get("MAE"), 2),
            test_rmse=_num(final.get("RMSE"), 2), test_within5=final.get("Within ±5 min (%)"),
            baselines={k: _num(v.get("MAE"), 2) for k, v in res.items() if not k.startswith("Final")},
            parameters=count(self.P.model),
            live=dict(seed=li.get("seed"), val_mae=round(li["val_MAE_update"], 3),
                      test_mae=_num(live_seed.get("test_MAE_update"), 2), parameters=count(self.P.live_model),
                      main_stops=self.main_stops,
                      main_station_names=li.get("main_station_names")),
            mode=i.get("mode"), node_features=i.get("node_features"),
            train_features=i.get("train_features"), calendar_features=i.get("calendar_features"),
            delay_range=list(DELAY_RANGE),
            n_dates=len(self.dates()), n_journeys=int(self.rec.journey.nunique()),
            n_services=int(self.rec.train_id.nunique()), n_stations=len(self.station_name),
            test_days=sorted({j.split("_")[0] for j, s in self.split.items() if s == "test"}))
