"""Live operations state: the timetable, each day's plan and the delays the
operator reports. Stored as JSON under state/ (no database needed).

    state/timetable.json         every service: number, type, run days, stops
    state/days/YYYY-MM-DD.json   that day's changes and reports
        run     {train_id: true|false}   runs / does not run this day
        stops   {train_id: [stops]}      stops and times changed for this day
        reports {train_id: {"s1": v, "updates": {"15": v}}}
                S1 = departure delay at Colombo Fort; updates = actual departure
                delay at a main station (S9, S15, S20, S26, S34)

The timetable starts from bundle/timetable.csv with run days from
recorded_data.csv (Forecaster.base_timetable) and is changed from the dashboard.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from datetime import date as Date
from pathlib import Path

from forecast import DELAY_RANGE

TYPES = ("slow", "semi-express", "express")
FIRST_DEP = (14 * 60 + 50, 20 * 60 + 5)        # departures the model was trained on
MIN_STOPS = 4
IMAGES = [f"t{i:02d}.jpg" for i in range(1, 20)]     # frontend/img/trains, credits.json


class OpsError(ValueError):
    pass


def _min(s):
    if not isinstance(s, str) or not re.fullmatch(r"\d{1,2}:\d{2}", s):
        raise OpsError(f"time '{s}' must be HH:MM")
    h, m = map(int, s.split(":"))
    if h > 23 or m > 59:
        raise OpsError(f"time '{s}' is not a valid time")
    return h * 60 + m


def _hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def _delay(v, what="delay"):
    lo, hi = DELAY_RANGE
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise OpsError(f"{what} must be a number of minutes")
    if not lo <= v <= hi:
        raise OpsError(f"{what} must be between {lo:g} (early) and {hi:g} minutes")
    return round(v, 1)


class Ops:
    def __init__(self, forecaster, state_dir):
        self.f = forecaster
        self.dir = Path(state_dir)
        (self.dir / "days").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.base = forecaster.base_timetable()
        self.main_stops = forecaster.main_stops
        self.stations = {r["seq"]: r["station"] for r in forecaster.route()}
        self.route_min = {r["seq"]: r["minutes"] for r in forecaster.route()}
        self._cache = {}
        f = self.dir / "timetable.json"
        if f.exists():
            self.tt = json.loads(f.read_text("utf-8"))
        else:
            self.tt = copy.deepcopy(self.base)
            for i, t in enumerate(self.tt.values()):
                t["image"] = IMAGES[i % len(IMAGES)]
            self._save_tt()

    # ---------------------------------------------------------- storage
    def _write(self, p, data):
        p.with_suffix(".tmp").write_text(json.dumps(data, indent=1), "utf-8")
        p.with_suffix(".tmp").replace(p)

    def _save_tt(self):
        self._write(self.dir / "timetable.json", self.tt)

    def _day_path(self, date):
        try:
            Date.fromisoformat(date)
        except (TypeError, ValueError):
            raise OpsError("date must be YYYY-MM-DD")
        return self.dir / "days" / f"{date}.json"

    def _day(self, date):
        p = self._day_path(date)
        d = json.loads(p.read_text("utf-8")) if p.exists() else {}
        for k in ("run", "stops", "reports"):
            d.setdefault(k, {})
        return d

    def _save_day(self, date, d):
        self._write(self._day_path(date), d)

    def _train(self, tid):
        if tid not in self.tt:
            raise OpsError(f"no train '{tid}'")
        return self.tt[tid]

    # ------------------------------------------------------- validation
    def clean_stops(self, stops):
        """Validate and normalise a stop list; raises OpsError with a message
        an operator can act on."""
        if not isinstance(stops, list) or len(stops) < MIN_STOPS:
            raise OpsError(f"a train needs at least {MIN_STOPS} stops")
        out, last_seq, last_dep = [], 0, -1
        for s in stops:
            seq = int(s.get("seq", 0))
            if seq not in self.stations:
                raise OpsError(f"unknown station number {seq}")
            if seq <= last_seq:
                raise OpsError("stops must follow the line order, Colombo Fort → Rambukkana")
            name = self.stations[seq]
            arr, dep = _min(s.get("arr", "")), _min(s.get("dep", ""))
            if dep < arr:
                raise OpsError(f"{name}: departure {_hm(dep)} is before arrival {_hm(arr)}")
            if arr < last_dep or dep <= last_dep:
                raise OpsError(f"{name}: times must be later than the previous stop")
            out.append(dict(seq=seq, station=name, arr=_hm(arr), dep=_hm(dep)))
            last_seq, last_dep = seq, dep
        if out[0]["seq"] != 1:
            raise OpsError("the first stop must be Colombo Fort: the forecast starts from "
                           "the departure delay there")
        first = _min(out[0]["dep"])
        if not FIRST_DEP[0] <= first <= FIRST_DEP[1]:
            raise OpsError(f"first departure {out[0]['dep']} is outside 14:50–20:05, the hours "
                           "the model was trained on, so its forecast would not be reliable")
        return out

    @staticmethod
    def clean_days(days):
        days = sorted({int(x) for x in days or []})
        if any(not 0 <= x <= 6 for x in days):
            raise OpsError("run days are 0 (Mon) … 6 (Sun)")
        return days

    # ------------------------------------------------------- timetable
    def timetable(self):
        with self.lock:
            return [dict(t, edited=self._edited(t)) for t in
                    sorted(self.tt.values(), key=lambda t: t["stops"][0]["dep"])]

    def _edited(self, t):
        b = self.base.get(t["id"])
        return bool(b) and (b["stops"] != t["stops"] or b["days"] != t["days"]
                            or b["type"] != t["type"])

    def draft(self, type_, dep, seqs):
        """Suggested times for a new stop pattern: typical running time between the
        chosen stops, scaled for the train type, 1 min dwell."""
        if type_ not in TYPES:
            raise OpsError("type must be slow, semi-express or express")
        seqs = sorted({int(s) for s in seqs})
        if any(s not in self.stations for s in seqs):
            raise OpsError("unknown station")
        ratio = self.f.running_ratio().get(type_, 1.0)
        t, out = _min(dep), []
        for i, s in enumerate(seqs):
            arr = t
            if i:
                run = (self.route_min[s] - self.route_min[seqs[i - 1]]) * ratio
                arr = t + max(2, round(run))
                t = arr + (1 if i < len(seqs) - 1 else 0)
            if t >= 24 * 60:
                raise OpsError("the journey would run past midnight")
            out.append(dict(seq=s, station=self.stations[s], arr=_hm(arr), dep=_hm(t)))
        return out

    def add_train(self, body, date):
        with self.lock:
            no = str(body.get("train_no", "")).strip().upper()
            if not re.fullmatch(r"[0-9A-Z][0-9A-Z\-]{0,9}", no):
                raise OpsError("train number: 1–10 letters or digits")
            if no in self.tt or any(t["train_no"] == no for t in self.tt.values()):
                raise OpsError(f"train {no} already exists")
            type_ = body.get("type")
            if type_ not in TYPES:
                raise OpsError("type must be slow, semi-express or express")
            stops = self.clean_stops(body.get("stops"))
            days = self.clean_days(body.get("days"))
            used = {t.get("image") for t in self.tt.values()}
            img = next((i for i in IMAGES if i not in used), IMAGES[len(self.tt) % len(IMAGES)])
            self.tt[no] = dict(id=no, train_no=no, type=type_, days=days, custom=True,
                               image=img, stops=stops)
            self._save_tt()
            if body.get("today_only") or not days:
                d = self._day(date)
                d["run"][no] = True
                self._save_day(date, d)
            return self.tt[no]

    def _drop_bad_updates(self, d, tid, stops):
        """A report at a station the train no longer stops at is dropped."""
        rep = d["reports"].get(tid)
        if rep and rep.get("updates"):
            seqs = {s["seq"] for s in stops}
            rep["updates"] = {k: v for k, v in rep["updates"].items() if int(k) in seqs}

    def update_train(self, tid, body, date):
        """scope 'day': change only this date's stops/times; 'permanent':
        change the timetable (type, run days, stops)."""
        with self.lock:
            t = self._train(tid)
            d = self._day(date)
            if body.get("scope") == "day":
                d["stops"][tid] = self.clean_stops(body.get("stops"))
                self._drop_bad_updates(d, tid, d["stops"][tid])
                self._save_day(date, d)
                return t
            if "stops" in body:
                t["stops"] = self.clean_stops(body["stops"])
            if "days" in body:
                t["days"] = self.clean_days(body["days"])
            if body.get("type") in TYPES:
                t["type"] = body["type"]
            self._save_tt()
            d["stops"].pop(tid, None)            # the new timetable applies today too
            self._drop_bad_updates(d, tid, t["stops"])
            self._save_day(date, d)
            return t

    def reset_train(self, tid, date):
        """Back to the recorded timetable (and drop today's changes)."""
        with self.lock:
            t = self._train(tid)
            if tid in self.base:
                b = self.base[tid]
                t.update(stops=copy.deepcopy(b["stops"]), days=list(b["days"]), type=b["type"])
                self._save_tt()
            d = self._day(date)
            d["stops"].pop(tid, None)
            d["run"].pop(tid, None)
            self._save_day(date, d)
            return t

    def reset_all(self, date):
        """Every recorded service back to its recorded stops and run days, and this
        date's run/stop changes dropped; trains added here are kept."""
        with self.lock:
            for tid, b in self.base.items():
                if tid in self.tt:
                    self.tt[tid].update(stops=copy.deepcopy(b["stops"]), days=list(b["days"]), type=b["type"])
            self._save_tt()
            d = self._day(date)
            for k in ("run", "stops"):
                d[k] = {t: v for t, v in d[k].items() if self.tt.get(t, {}).get("custom")}
            self._save_day(date, d)

    def delete_train(self, tid):
        with self.lock:
            t = self._train(tid)
            if not t.get("custom"):
                raise OpsError("only trains added here can be deleted; switch a "
                               "timetabled train off with its run days instead")
            del self.tt[tid]
            self._save_tt()

    # --------------------------------------------------------- reports
    def set_run(self, tid, date, run):
        with self.lock:
            self._train(tid)
            d = self._day(date)
            d["run"][tid] = bool(run)
            if not run:                    # a cancelled run has nothing to forecast
                d["reports"].pop(tid, None)
            self._save_day(date, d)

    def _stops_today(self, tid, d):
        return d["stops"].get(tid, self.tt[tid]["stops"])

    def set_s1(self, tid, date, value):
        """Departure delay at Colombo Fort; None clears the train's reports."""
        with self.lock:
            self._train(tid)
            d = self._day(date)
            if value is None or value == "":
                d["reports"].pop(tid, None)
            else:
                rep = d["reports"].setdefault(tid, {"s1": None, "updates": {}})
                rep["s1"] = _delay(value, "Colombo Fort delay")
            self._save_day(date, d)

    def set_update(self, tid, date, stop, value):
        """Actual departure delay at a main station; None removes that report."""
        with self.lock:
            self._train(tid)
            stop = int(stop)
            if stop not in self.main_stops:
                raise OpsError("reports are taken at the main stations only: "
                               + ", ".join(self.stations[k] for k in self.main_stops))
            d = self._day(date)
            rep = d["reports"].get(tid)
            if not rep or rep.get("s1") is None:
                raise OpsError("enter the Colombo Fort departure delay first")
            if stop not in {s["seq"] for s in self._stops_today(tid, d)}:
                raise OpsError(f"this train does not stop at {self.stations[stop]} today")
            if value is None or value == "":
                rep["updates"].pop(str(stop), None)
            else:
                rep["updates"][str(stop)] = _delay(value, f"delay at {self.stations[stop]}")
            self._save_day(date, d)

    def clear_reports(self, date):
        with self.lock:
            d = self._day(date)
            d["reports"] = {}
            self._save_day(date, d)

    # ------------------------------------------------------ operated days
    def operated(self, until):
        """Days run on this dashboard after the recorded data, up to `until`: every
        train that had a forecast, with its predicted delay at the final stop."""
        self._day_path(until)
        last_rec = max(self.f.dates())
        runs, days = [], []
        for p in sorted((self.dir / "days").glob("*.json")):
            date = p.stem
            if not (last_rec < date <= until):
                continue
            if not json.loads(p.read_text("utf-8")).get("reports"):
                continue
            days.append(date)
            for t in self.live(date)["trains"]:
                if t["has_forecast"]:
                    runs.append(dict(date=date, train_id=t["train_id"], train_no=t["train_no"],
                                     type=t["type"], final=t["predicted_final"], forecast=True))
        return dict(recorded_until=last_rec, until=until, days=days, runs=runs)

    # ------------------------------------------------------------- live
    def live(self, date):
        """Every service in the timetable for `date`: whether it runs, its stops
        for the day, the reports and the model's forecast."""
        with self.lock:
            d = self._day(date)
            wd = Date.fromisoformat(date).weekday()
            trains = []
            for t in self.tt.values():
                runs = d["run"].get(t["id"], wd in t["days"])
                stops = [dict(s, dep_min=_min(s["dep"]), arr_min=_min(s["arr"]))
                         for s in self._stops_today(t["id"], d)]
                rep = d["reports"].get(t["id"]) or {}
                trains.append(dict(t, stops=stops, runs=runs, changed_today=t["id"] in d["stops"],
                                   rep=dict(s1=rep.get("s1"), updates=dict(rep.get("updates") or {}))))
            running = [t for t in trains if t["runs"]]
            key = hashlib.sha1(json.dumps([date, [(t["id"], t["type"], t["stops"], t["rep"])
                                                  for t in running]], sort_keys=True).encode()).hexdigest()
            fc = self._cache.get(key)
            if fc is None:
                fc = self.f.plan(date, running, {t["id"]: t["rep"] for t in running})
                if len(self._cache) > 64:
                    self._cache.clear()
                self._cache[key] = fc

        out = []
        for t in trains:
            f = fc.get(t["id"]) if t["runs"] else None
            rep, ups = t["rep"], {int(k): v for k, v in t["rep"]["updates"].items()}
            stops = []
            for s in t["stops"]:
                k = s["seq"]
                reported = rep["s1"] if k == 1 else ups.get(k)
                x = f.get(k) if f else None
                stops.append(dict(
                    seq=k, station=s["station"], arr=s["arr"], dep=s["dep"],
                    arr_min=s["arr_min"], dep_min=s["dep_min"], main=k in self.main_stops,
                    reported=reported, forecast=x[0] if x else None, band=x[1] if x else None,
                    source=x[2] if x else None))
            last = stops[-1]
            rep_stops = [s for s in stops if s["reported"] is not None]
            lr = rep_stops[-1] if rep_stops else None
            peak = max((s["forecast"] for s in stops if s["forecast"] is not None), default=None)
            out.append(dict(
                train_id=t["id"], train_no=t["train_no"], type=t["type"], days=t["days"],
                record=(self.base.get(t["id"]) or {}).get("record"),
                custom=bool(t.get("custom")), image=t.get("image"), runs=t["runs"],
                changed_today=t["changed_today"], edited=self._edited(self.tt[t["id"]]),
                origin=stops[0]["station"], terminus=last["station"],
                sched_start=stops[0]["dep"], sched_end=last["arr"],
                start_min=stops[0]["dep_min"], end_min=last["arr_min"],
                n_stops=len(stops), s1=rep["s1"], reported=len(rep_stops), has_forecast=bool(f),
                live_update=bool(f) and any(s["source"] == "live model" for s in stops),
                last_reported=lr["reported"] if lr else None,
                last_reported_at=lr["station"] if lr else None,
                last_reported_seq=lr["seq"] if lr else None,
                main_stops=[s["seq"] for s in stops if s["main"]],
                predicted_final=last["forecast"], band_final=last["band"],
                predicted_peak=peak, stops=stops))
        out.sort(key=lambda t: t["start_min"])
        return dict(date=date, weekday=Date.fromisoformat(date).weekday(),
                    main_stops=self.main_stops, delay_range=list(DELAY_RANGE), trains=out)
