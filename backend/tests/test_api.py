"""Endpoint tests through FastAPI's TestClient (state in a temporary folder)."""
import pytest
from fastapi.testclient import TestClient

DATE = "2026-12-31"
ADMIN = ("admin@slr.lk", "railway123")


@pytest.fixture(scope="module")
def main():
    import main as m
    return m


def _client(main, who=ADMIN):
    c = TestClient(main.app)
    if who:
        r = c.post("/api/auth/login", json={"email": who[0], "password": who[1]})
        assert r.status_code == 200, r.text
    return c


def test_requires_sign_in(main):
    c = _client(main, None)
    assert c.get("/api/info").status_code == 401
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert c.get("/login").status_code == 200


def test_login_cookie_and_logout(main):
    c = _client(main)
    assert c.get("/api/auth/me").json()["role"] == "admin"
    assert c.get("/", follow_redirects=False).status_code == 200
    tok = c.cookies.get("slrdf_session")
    c.post("/api/auth/logout")
    c2 = TestClient(main.app); c2.cookies.set("slrdf_session", tok)
    assert c2.get("/api/info").status_code == 401          # revoked server-side


def test_lockout_after_five_failures(main):
    c = TestClient(main.app)
    for _ in range(5):
        assert c.post("/api/auth/login", json={"email": "nobody@slr.lk", "password": "x"}).status_code == 401
    assert c.post("/api/auth/login", json={"email": "nobody@slr.lk", "password": "x"}).status_code == 429


def test_request_access_and_admin_approval(main):
    pub = TestClient(main.app)
    who = ("operator@slr.lk", "Station#2026")
    assert pub.post("/api/auth/request", json={"name": "Test Operator", "email": who[0], "password": "weak"}).status_code == 422
    assert pub.post("/api/auth/request", json={"name": "Test Operator", "email": who[0], "password": who[1]}).status_code == 200
    r = pub.post("/api/auth/login", json={"email": who[0], "password": who[1]})
    assert r.status_code == 403 and "waiting" in r.json()["detail"]
    admin = _client(main)
    acc = admin.get("/api/admin/accounts").json()
    assert any(x["email"] == who[0] for x in acc["requests"])
    admin.post(f"/api/admin/requests/{who[0]}", json={"approve": True, "role": "user"})
    op = _client(main, who)
    assert op.get("/api/auth/me").json()["role"] == "user"
    assert op.get("/api/admin/accounts").status_code == 403            # operators: no admin routes
    assert op.get("/api/live", params={"date": DATE}).status_code == 200
    assert admin.delete(f"/api/admin/users/{who[0]}").status_code == 200
    assert op.get("/api/info").status_code == 401


def test_model_and_data_endpoints(main):
    c = _client(main)
    i = c.get("/api/info").json()
    assert i["loaded"] and i["test_mae"] == pytest.approx(6.61) and i["live"]["seed"] == 4
    dates = c.get("/api/dates").json()
    assert dates[0] == "2026-05-01" and dates[-1] == "2026-07-31"
    days = c.get("/api/history/days").json()
    assert sum(d["split"] == "test" for d in days) == 15
    sv = c.get("/api/services", params={"date": "2026-07-20"}).json()
    assert sv and "main_stops" in sv[0]
    assert c.get("/api/services", params={"date": "2026-01-01"}).status_code == 404
    assert len(c.get("/api/route").json()) == 38
    h = c.get("/api/history").json()
    assert h["runs"] and h["band"]
    rp = c.post("/api/replay", json={"train_id": sv[0]["train_id"], "date": "2026-07-20"}).json()
    assert rp["mae"] is not None and rp["cf_mae"] is not None
    st = next(s for s in sv if 26 in s["main_stops"])
    rp2 = c.post("/api/replay", json={"train_id": st["train_id"], "date": "2026-07-20", "stop": 26}).json()
    assert rp2["update_stop"] == 26
    m = c.post("/api/forecast", json={"train_id": st["train_id"], "date": "2026-07-20", "s1_delay": 4,
                                      "update": {"stop": 26, "delay": 11}}).json()
    assert next(s for s in m["stops"] if s["seq"] == 26)["source"] == "reported"
    assert c.post("/api/forecast", json={"train_id": st["train_id"], "date": "2026-07-20", "s1_delay": 200}).status_code == 422


def test_live_flow(main):
    c = _client(main)
    lv = c.get("/api/live", params={"date": DATE}).json()
    tr = [t for t in lv["trains"] if t["runs"]]
    assert tr and lv["main_stops"] == [9, 15, 20, 26, 34]
    t = next(x for x in tr if 20 in x["main_stops"])
    assert c.post("/api/live/update", json={"date": DATE, "train_id": t["train_id"], "stop": 20, "delay": 5}).status_code == 422
    lv = c.post("/api/live/s1", json={"date": DATE, "train_id": t["train_id"], "s1_delay": 2}).json()
    x = next(y for y in lv["trains"] if y["train_id"] == t["train_id"])
    assert x["has_forecast"] and x["stops"][-1]["band"] is not None
    lv = c.post("/api/live/update", json={"date": DATE, "train_id": t["train_id"], "stop": 20, "delay": 9}).json()
    x = next(y for y in lv["trains"] if y["train_id"] == t["train_id"])
    assert x["live_update"] and x["last_reported_at"] == "Veyangoda"
    assert c.post("/api/live/s1", json={"date": DATE, "train_id": t["train_id"], "s1_delay": -9}).status_code == 422
    lv = c.post("/api/live/run", json={"date": DATE, "train_id": t["train_id"], "run": False}).json()
    assert not next(y for y in lv["trains"] if y["train_id"] == t["train_id"])["runs"]
    c.post("/api/live/run", json={"date": DATE, "train_id": t["train_id"], "run": True})
    lv = c.post("/api/live/clear", json={"date": DATE}).json()
    assert not any(y["has_forecast"] for y in lv["trains"])
    op = c.get("/api/history/operated", params={"until": DATE}).json()
    assert op["recorded_until"] == "2026-07-31"


def test_timetable_routes(main):
    c = _client(main)
    assert c.get("/api/timetable").json()
    d = c.post("/api/timetable/draft", json={"type": "semi-express", "dep": "17:10", "seqs": [1, 2, 9, 15, 20, 38]}).json()
    assert len(d) == 6 and d[0]["dep"] == "17:10"
    r = c.post("/api/timetable", json={"date": DATE, "train_no": "8100", "type": "semi-express", "today_only": True,
                                       "stops": [{"seq": s["seq"], "arr": s["arr"], "dep": s["dep"]} for s in d]})
    assert r.status_code == 200
    lv = c.post("/api/live/s1", json={"date": DATE, "train_id": "8100", "s1_delay": 3}).json()
    assert next(t for t in lv["trains"] if t["train_id"] == "8100")["has_forecast"]
    t = next(x for x in lv["trains"] if not x["custom"] and x["runs"])
    stops = [{"seq": s["seq"], "arr": s["arr"], "dep": s["dep"]} for s in t["stops"]]
    lv = c.put(f"/api/timetable/{t['train_id']}", json={"date": DATE, "scope": "day", "stops": stops[:4] + stops[-1:]}).json()
    assert next(x for x in lv["trains"] if x["train_id"] == t["train_id"])["changed_today"]
    lv = c.put(f"/api/timetable/{t['train_id']}", json={"date": DATE, "scope": "permanent", "days": [0, 1]}).json()
    assert next(x for x in lv["trains"] if x["train_id"] == t["train_id"])["edited"]
    lv = c.post(f"/api/timetable/{t['train_id']}/reset", json={"date": DATE}).json()
    assert not next(x for x in lv["trains"] if x["train_id"] == t["train_id"])["edited"]
    assert c.post("/api/timetable/reset-all", json={"date": DATE}).status_code == 200
    assert c.delete(f"/api/timetable/{t['train_id']}", params={"date": DATE}).status_code == 422
    assert c.delete("/api/timetable/8100", params={"date": DATE}).status_code == 200
    bad = c.put(f"/api/timetable/{t['train_id']}", json={"date": DATE, "scope": "day", "stops": stops[:2]})
    assert bad.status_code == 422 and "at least 4" in bad.json()["detail"]
