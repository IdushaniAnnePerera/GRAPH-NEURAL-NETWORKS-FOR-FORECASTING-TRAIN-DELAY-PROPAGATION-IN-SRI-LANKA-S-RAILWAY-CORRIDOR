"""FastAPI service for the SLR Delay Forecaster (GATv2-GRU, Notebook 17 bundle).

    python -m uvicorn main:app --port 8000     (from backend/)

Every /api route except sign-in and access requests needs a signed-in session;
/api/admin/ routes need an administrator. The dashboard at / redirects to
/login when there is no session. See README.md for the full API table.
"""
from __future__ import annotations

import os
from pathlib import Path


def _load_env(path: Path) -> None:
    """KEY=VALUE lines from .env (repo root), without overriding real variables."""
    if not path.exists():
        return
    for line in path.read_text("utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


ROOT = Path(__file__).resolve().parent.parent
_load_env(ROOT / ".env")

from fastapi import FastAPI, HTTPException, Query, Request, Response  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import auth  # noqa: E402
from forecast import Forecaster  # noqa: E402
from ops import Ops, OpsError  # noqa: E402

BUNDLE = Path(os.environ.get("SLRDF_BUNDLE", ROOT / "bundle"))
STATE = Path(os.environ.get("SLRDF_STATE", ROOT / "state"))
FRONTEND = ROOT / "frontend"

# startup check: refuse to start without a complete bundle, naming what is missing
fc = Forecaster(BUNDLE)
ops = Ops(fc, STATE)

app = FastAPI(title="SLR Delay Forecaster", version="2.0")
auth.ensure_default_user()

PUBLIC_API = {"/api/auth/login", "/api/auth/logout", "/api/auth/request"}


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in PUBLIC_API:
        user = auth.read_token(request.cookies.get(auth.COOKIE))
        if user is None:
            return JSONResponse({"detail": "not signed in"}, status_code=401)
        request.state.user = user
        if path.startswith("/api/admin/") and not auth.is_admin(user):
            return JSONResponse({"detail": "administrators only"}, status_code=403)
    response = await call_next(request)
    if path.startswith("/static/") and path.endswith((".js", ".html", ".css", ".json")):
        response.headers["Cache-Control"] = "no-cache"   # always revalidate
    return response


@app.exception_handler(OpsError)
def _ops_error(request: Request, exc: OpsError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


def _ip(request: Request) -> str:
    return request.client.host if request.client else "?"


# ------------------------------------------------------------------ auth
class LoginIn(BaseModel):
    email: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=256)
    remember: bool = False


@app.post("/api/auth/login")
def login(body: LoginIn, request: Request, response: Response):
    ip, email = _ip(request), auth.norm_email(body.email)
    wait = auth.locked_out(email, ip)
    if wait:
        raise HTTPException(429, f"Too many failed attempts. Try again in {max(1, wait // 60)} min.")
    if not auth.authenticate(email, body.password, ip):
        if auth.pending(email, body.password):
            raise HTTPException(403, "Your access request is waiting for an administrator's approval.")
        raise HTTPException(401, "Incorrect email address or password.")
    ttl = auth.REMEMBER_TTL if body.remember else auth.SESSION_TTL
    response.set_cookie(auth.COOKIE, auth.make_token(email, ttl),
                        max_age=ttl if body.remember else None,   # session cookie otherwise
                        httponly=True, samesite="lax", path="/",
                        secure=request.url.scheme == "https")
    return {"user": email}


class AccessIn(BaseModel):
    name: str = Field(..., max_length=120)
    email: str = Field(..., max_length=120)
    password: str = Field(..., max_length=256)


@app.post("/api/auth/request")
def request_access(body: AccessIn, request: Request):
    ip = _ip(request)
    if auth.locked_out("access-request", ip):
        raise HTTPException(429, "Too many requests from this computer. Try again later.")
    auth._record_fail("access-request", ip)       # counts every request, not only failures
    try:
        auth.request_access(body.name, body.email, body.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"ok": True}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    auth.revoke(request.cookies.get(auth.COOKIE))
    response.delete_cookie(auth.COOKIE, path="/", httponly=True, samesite="lax")
    return {"ok": True}


@app.post("/logout")
def logout_form(request: Request):
    """Plain form POST from the dashboard's Sign out button; works without JS."""
    auth.revoke(request.cookies.get(auth.COOKIE))
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(auth.COOKIE, path="/", httponly=True, samesite="lax")
    resp.headers["Cache-Control"] = "no-store"
    return resp


class PasswordIn(BaseModel):
    current: str = Field(..., min_length=1, max_length=256)
    new: str = Field(..., min_length=1, max_length=256)


def _check_new_password(pw: str) -> None:
    need = auth.password_problems(pw)
    if need:
        raise HTTPException(422, "New password needs " + ", ".join(need) + ".")


@app.post("/api/auth/password")
def change_password(body: PasswordIn, request: Request):
    user = request.state.user
    if not auth.authenticate(user, body.current, _ip(request)):
        raise HTTPException(403, "Current password is incorrect.")
    _check_new_password(body.new)
    auth.set_password(user, body.new)
    return {"ok": True}


@app.get("/api/auth/me")
def me(request: Request):
    u = auth.user_info(request.state.user)
    return {"user": u["email"], "name": u["name"], "role": u["role"]}


# ----------------------------------------------------------------- admin
@app.get("/api/admin/accounts")
def admin_accounts():
    return {"users": auth.list_users(), "requests": auth.list_requests()}


class DecideIn(BaseModel):
    approve: bool
    role: str = Field("user", pattern="^(user|admin)$")


@app.post("/api/admin/requests/{email}")
def admin_decide(email: str, body: DecideIn):
    try:
        auth.decide(email, body.approve, body.role)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    return admin_accounts()


class SetPasswordIn(BaseModel):
    new: str = Field(..., max_length=256)


@app.post("/api/admin/users/{email}/password")
def admin_set_password(email: str, body: SetPasswordIn):
    if auth.user_info(email) is None:
        raise HTTPException(404, "No such account.")
    _check_new_password(body.new)
    auth.set_password(email, body.new)
    return {"ok": True}


@app.delete("/api/admin/users/{email}")
def admin_remove(email: str, request: Request):
    if auth.norm_email(email) == request.state.user:
        raise HTTPException(422, "You cannot remove your own account.")
    try:
        auth.remove_user(email)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return admin_accounts()


# ------------------------------------------------------- model and data
@app.get("/api/info")
def info():
    return {"loaded": True, **fc.info()}


@app.get("/api/dates")
def dates():
    return fc.dates()


@app.get("/api/history/days")
def history_days():
    return fc.day_index()


@app.get("/api/services")
def services(date: str = Query(..., description="YYYY-MM-DD")):
    out = fc.services(date)
    if not out:
        raise HTTPException(404, f"no recorded services on {date}")
    return out


@app.get("/api/route")
def route():
    return fc.route()


@app.get("/api/history")
def history():
    return fc.history()


@app.get("/api/history/operated")
def history_operated(until: str = Query(..., description="YYYY-MM-DD, the dashboard's date")):
    return ops.operated(until)


class UpdateIn(BaseModel):
    stop: int
    delay: float


class ForecastIn(BaseModel):
    train_id: str
    date: str
    s1_delay: float
    update: UpdateIn | None = None


@app.post("/api/forecast")
def forecast(body: ForecastIn):
    try:
        return fc.forecast(body.train_id, body.date, body.s1_delay,
                           body.update.model_dump() if body.update else None)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


class ReplayIn(BaseModel):
    train_id: str
    date: str
    stop: int | None = None


@app.post("/api/replay")
def replay(body: ReplayIn):
    try:
        return fc.replay(body.train_id, body.date, body.stop)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


# ------------------------------------------------------- live operations
class S1In(BaseModel):
    date: str
    train_id: str
    s1_delay: float | None


class LiveUpdateIn(BaseModel):
    date: str
    train_id: str
    stop: int
    delay: float | None


class RunIn(BaseModel):
    date: str
    train_id: str
    run: bool


class DateIn(BaseModel):
    date: str


@app.get("/api/live")
def live(date: str = Query(..., description="YYYY-MM-DD")):
    return ops.live(date)


@app.post("/api/live/s1")
def live_s1(body: S1In):
    ops.set_s1(body.train_id, body.date, body.s1_delay)
    return ops.live(body.date)


@app.post("/api/live/update")
def live_update(body: LiveUpdateIn):
    ops.set_update(body.train_id, body.date, body.stop, body.delay)
    return ops.live(body.date)


@app.post("/api/live/run")
def live_run(body: RunIn):
    ops.set_run(body.train_id, body.date, body.run)
    return ops.live(body.date)


@app.post("/api/live/clear")
def live_clear(body: DateIn):
    ops.clear_reports(body.date)
    return ops.live(body.date)


# ------------------------------------------------------------- timetable
class StopIn(BaseModel):
    seq: int
    arr: str
    dep: str


class TrainIn(BaseModel):
    date: str
    train_no: str = Field(..., max_length=10)
    type: str
    days: list[int] = []
    today_only: bool = False
    stops: list[StopIn]


class TrainEditIn(BaseModel):
    date: str
    scope: str = Field("permanent", pattern="^(day|permanent)$")
    type: str | None = None
    days: list[int] | None = None
    stops: list[StopIn] | None = None


class DraftIn(BaseModel):
    type: str
    dep: str
    seqs: list[int] = Field(..., max_length=38)


@app.get("/api/timetable")
def timetable():
    return ops.timetable()


@app.post("/api/timetable/draft")
def timetable_draft(body: DraftIn):
    return ops.draft(body.type, body.dep, body.seqs)


@app.post("/api/timetable")
def timetable_add(body: TrainIn):
    ops.add_train(dict(body.model_dump(), stops=[s.model_dump() for s in body.stops]), body.date)
    return ops.live(body.date)


@app.put("/api/timetable/{tid}")
def timetable_edit(tid: str, body: TrainEditIn):
    data = body.model_dump(exclude_none=True)
    if body.stops is not None:
        data["stops"] = [s.model_dump() for s in body.stops]
    ops.update_train(tid, data, body.date)
    return ops.live(body.date)


@app.post("/api/timetable/reset-all")
def timetable_reset_all(body: DateIn):
    ops.reset_all(body.date)
    return ops.live(body.date)


@app.post("/api/timetable/{tid}/reset")
def timetable_reset(tid: str, body: DateIn):
    ops.reset_train(tid, body.date)
    return ops.live(body.date)


@app.delete("/api/timetable/{tid}")
def timetable_delete(tid: str, date: str = Query(...)):
    ops.delete_train(tid)
    return ops.live(date)


# -------------------------------------------------------------- frontend
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    def _signed_in(request: Request) -> bool:
        return auth.read_token(request.cookies.get(auth.COOKIE)) is not None

    @app.get("/")
    def index(request: Request):
        if not _signed_in(request):
            return RedirectResponse("/login", status_code=303)
        return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/login")
    def login_page(request: Request):
        if _signed_in(request):
            return RedirectResponse("/", status_code=303)
        return FileResponse(FRONTEND / "login.html", headers={"Cache-Control": "no-store"})
