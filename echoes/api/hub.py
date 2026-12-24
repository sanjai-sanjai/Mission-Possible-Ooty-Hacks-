"""Center Hub: phones as forest cameras, all watched on one screen.

Two doors, kept apart on purpose:
  router   on the normal ECHOES server. Only the dashboard uses it: add or remove a camera, get its QR code, and one
           stream that carries everything the phones send.
  phone    a very small https server on the local network, opened when the first camera is added. It knows only the camera
           page and what that page sends, and only for a camera's own secret link. Nothing else of ECHOES can be reached
           there: no records, no settings, no other camera.

The picture normally travels straight from the phone's browser to the dashboard's browser (WebRTC, inside the local
network, encrypted); this server only passes on the two connection notes. Until that works, and where a network blocks
it, the phone sends single pictures through this server instead. Detection is not here: the dashboard analyses the pictures with the same
engine as the Live camera page (/api/live/frame). Cameras live in memory, so a restart of ECHOES forgets them.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import secrets
import socket
import struct
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from ..config import REPO, STORE
from ..services import lan
from ..utils.logs import log
from .security import Principal, limiter, require

PAGE = REPO / "apps" / "phone"
MAX_CAMERAS = 9
ALIVE_S = 6.0            # a phone reports every 2 seconds
ANSWER_S = 8.0           # how long a phone waits for the dashboard to answer
MAX_NOTE, MAX_PICTURE = 64 * 1024, 1_500_000
LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # nothing that looks like something else, in case a link is typed


class Cam:
    def __init__(self, n: int):
        self.id, self.code = secrets.token_hex(4), "".join(secrets.choice(LETTERS) for _ in range(12))
        self.n, self.name = n, f"Camera {n}"
        self.phone: str | None = None         # the browser that holds this camera
        self.seen = 0.0
        self.mode = ""                        # "" connecting, "rtc" direct video, "jpeg" single pictures
        self.offers, self.offer, self.answer = 0, None, None
        self.want = 1                         # rises when the phone has to connect again
        self.picture: bytes | None = None
        self.pictures = 0

    @property
    def state(self) -> str:
        if self.phone is None and not self.offers and not self.pictures and not self.seen:
            return "waiting"
        return "connected" if self.phone and time.monotonic() - self.seen < ALIVE_S else "lost"


class Hub:
    def __init__(self):
        self.lock = threading.RLock()         # the two servers run in two threads
        self.cams: dict[str, Cam] = {}
        self.session, self.watching, self.host, self.port = 0, False, None, None
        self._server = self._thread = None

    # ------------------------------------------------------------------------------------------------ cameras
    def add(self) -> Cam:
        with self.lock:
            if len(self.cams) >= MAX_CAMERAS:
                raise HTTPException(409, f"Center Hub can watch {MAX_CAMERAS} cameras at a time")
            used = {c.n for c in self.cams.values()}
            c = Cam(next(i for i in range(1, MAX_CAMERAS + 1) if i not in used))
            self.cams[c.id] = c
            return c

    def get(self, cid: str) -> Cam:
        c = self.cams.get(cid)
        if c is None:
            raise HTTPException(404, "this camera was removed")
        return c

    def by_code(self, code: str) -> Cam | None:
        return next((c for c in list(self.cams.values()) if secrets.compare_digest(c.code.encode(), code.encode())), None)

    def url(self, c: Cam) -> str | None:
        return f"https://{self.host}:{self.port}/c/{c.code}" if self.host and self.port else None

    def view(self) -> dict:
        """What the dashboard shows"""
        with self.lock:
            return dict(max=MAX_CAMERAS, cameras=[dict(id=c.id, name=c.name, url=self.url(c), state=c.state, mode=c.mode, offer=c.offer)
                                                  for c in self.cams.values()])

    # ------------------------------------------------------------------------------------------------ the phone door
    def open(self):
        """Start the https server for phones (once), and keep its address and certificate up to date"""
        import uvicorn

        if Path("/.dockerenv").exists():
            raise HTTPException(409, "Center Hub works when ECHOES runs directly on the laptop, not in Docker")
        nets = lan.networks()
        if not nets:
            raise HTTPException(409, "This laptop is not on a network. Connect it to the same Wi-Fi or hotspot as the phone, then try again.")
        with self.lock:
            ips = [n["ip"] for n in nets]
            if self.host not in ips:
                self.host = ips[0]
            crt, key, new = lan.certificate(STORE / "hub", ips)
            if self._server and self._thread.is_alive():
                if new:
                    self._server.config.ssl.load_cert_chain(crt, key)
                return
            sock, first = None, int(os.environ.get("ECHOES_HUB_PORT", "8443"))
            for port in range(first, first + 10):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    sock.bind(("0.0.0.0", port))
                    break
                except OSError:
                    sock.close()
                    sock = None
            if sock is None:
                raise HTTPException(409, f"The ports {first} to {first + 9} are all in use on this laptop")
            cfg = uvicorn.Config(phone, ssl_certfile=str(crt), ssl_keyfile=str(key), log_level="warning", access_log=False, lifespan="off",
                                 server_header=False, timeout_keep_alive=20, timeout_graceful_shutdown=1)
            self._server = uvicorn.Server(cfg)
            self._thread = threading.Thread(target=self._server.run, kwargs=dict(sockets=[sock]), name="hub-phones", daemon=True)
            self._thread.start()
            t0 = time.monotonic()
            while not self._server.started and self._thread.is_alive() and time.monotonic() - t0 < 8:
                time.sleep(0.02)
            if not self._server.started:
                self._server = None
                raise HTTPException(500, "The phone connection could not be started")
            self.port = port
            log(f"Center Hub: phones can connect on port {port}")

    def close(self):
        if self._server:
            self._server.should_exit = True
            self._thread.join(3)
            self._server = self._thread = self.port = None


HUB = Hub()


# --------------------------------------------------------------------------------------------- the dashboard's side
router = APIRouter(prefix="/api/hub", tags=["center hub"])


@router.get("")
def hub_state(p: Principal = Depends(require("researcher"))):
    return dict(HUB.view(), networks=lan.networks(), host=HUB.host, watching=HUB.watching)


@router.post("/cameras", status_code=201)
def add_camera(p: Principal = Depends(require("researcher"))):
    HUB.open()
    c = HUB.add()
    return dict(id=c.id, name=c.name, url=HUB.url(c))


@router.put("/cameras/{cid}")
def rename_camera(cid: str, body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    c, name = HUB.get(cid), " ".join(str(body.get("name") or "").split())[:40]
    if not name:
        raise HTTPException(422, "give the camera a name")
    c.name = name
    return dict(id=c.id, name=c.name)


@router.delete("/cameras/{cid}")
def remove_camera(cid: str, p: Principal = Depends(require("researcher"))):
    HUB.get(cid)
    HUB.cams.pop(cid, None)
    return dict(removed=cid)


@router.put("/network")
def choose_network(body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    """For a laptop on two networks: the address the QR codes should use"""
    if body.get("host") not in [n["ip"] for n in lan.networks()]:
        raise HTTPException(422, "this laptop does not have that address")
    HUB.host = body["host"]
    return dict(host=HUB.host)


@router.get("/cameras/{cid}/qr.svg")
def qr_code(cid: str, p: Principal = Depends(require("researcher"))):
    import segno

    out = io.BytesIO()
    segno.make(HUB.url(HUB.get(cid)) or "", error="m", micro=False).save(out, kind="svg", border=2, dark="#12312b", light="#ffffff", xmldecl=False, omitsize=True)
    return Response(out.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@router.post("/cameras/{cid}/answer")
def answer(cid: str, body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    c = HUB.get(cid)
    with HUB.lock:
        if not c.offer or c.offer["n"] != body.get("n"):
            raise HTTPException(409, "the phone has already started a newer connection")
        c.answer, c.offer = dict(n=body["n"], sdp=str(body.get("sdp") or "")[:MAX_NOTE]), None
    return dict(ok=True)


def message(kind: str, data: bytes = b"") -> bytes:
    """S state (JSON), F picture (camera id + JPEG), P still here, T another window took over"""
    return kind.encode() + struct.pack(">I", len(data)) + data


async def feed():
    """Everything the dashboard needs, over one connection: a browser allows only six at a time"""
    with HUB.lock:
        HUB.session += 1
        me, HUB.watching = HUB.session, True
        for c in HUB.cams.values():            # a new dashboard window has no video yet, so every phone connects again
            c.want, c.offer = c.want + 1, None
    last, sent, beat = None, {}, time.monotonic()
    try:
        while HUB.session == me:
            state = json.dumps(HUB.view())
            if state != last:
                last = state
                yield message("S", state.encode())
            for c in list(HUB.cams.values()):
                if c.picture and c.mode == "jpeg" and sent.get(c.id) != c.pictures:
                    sent[c.id] = c.pictures
                    yield message("F", c.id.encode() + c.picture)
            if time.monotonic() - beat > 4:
                beat = time.monotonic()
                yield message("P")
            await asyncio.sleep(0.04)
        yield message("T")
    finally:
        if HUB.session == me:
            HUB.watching = False


@router.get("/stream")
def stream(p: Principal = Depends(require("researcher"))):
    return StreamingResponse(feed(), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------------- the phone's side
phone = FastAPI(title="ECHOES phone camera", docs_url=None, redoc_url=None, openapi_url=None)
GONE = "This link has ended. Scan the code in Center Hub again."


@phone.middleware("http")
async def guard(request: Request, call_next):
    ip = request.client.host if request.client else "?"
    try:
        limiter.check(f"phone:{ip}", 5400, 400)
    except HTTPException as e:
        return JSONResponse({"detail": e.detail}, status_code=429, headers=e.headers)
    r = await call_next(request)
    r.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                      "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; connect-src 'self'; media-src 'self' blob:; base-uri 'none'; form-action 'none'"})
    return r


def _cam(code: str, request: Request) -> Cam:
    c = HUB.by_code(code)
    if c is None:
        limiter.check(f"phone-guess:{request.client.host if request.client else '?'}", 20, 15)  # nobody can try many links
        raise HTTPException(404, GONE)
    return c


async def _read(request: Request, limit: int) -> bytes:
    out = bytearray()
    async for part in request.stream():
        out += part
        if len(out) > limit:
            raise HTTPException(413, "too large")
    return bytes(out)


async def _note(code: str, request: Request) -> tuple[Cam, dict]:
    """One JSON message of the phone that holds this camera. A second phone cannot take over a camera in use."""
    c = _cam(code, request)
    try:
        body = json.loads(await _read(request, MAX_NOTE))
        who = str(body["phone"])[:40]
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(422, "not understood") from e
    _hold(c, who)
    return c, body


def _hold(c: Cam, who: str):
    with HUB.lock:
        if not who:
            raise HTTPException(422, "not understood")
        if c.phone != who:
            if c.state == "connected":
                raise HTTPException(409, "Another phone is using this camera. Add one more camera in Center Hub and scan its code.")
            c.phone, c.mode, c.offer, c.answer, c.picture = who, "", None, None, None
        c.seen = time.monotonic()


@phone.get("/c/{code}", response_class=HTMLResponse)
def camera_page(code: str, request: Request):
    try:
        _cam(code, request)
    except HTTPException as e:
        return HTMLResponse('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ECHOES camera</title>'
                            f'<link rel="stylesheet" href="/cam.css"><body><main class="end"><h1>This link has ended</h1><p>{GONE.split(". ")[1]}</p></main></body></html>', status_code=e.status_code)
    return HTMLResponse((PAGE / "cam.html").read_text("utf8"))


@phone.get("/cam.js")
def camera_script():
    return FileResponse(PAGE / "cam.js", media_type="text/javascript")


@phone.get("/cam.css")
def camera_style():
    return FileResponse(PAGE / "cam.css", media_type="text/css")


@phone.post("/c/{code}/beat")
async def beat(code: str, request: Request):
    """Every 2 seconds: "I am still here", and what the phone should know"""
    c, body = await _note(code, request)
    c.mode = body.get("mode") if body.get("mode") in ("rtc", "jpeg") else ""
    return dict(name=c.name, want=c.want, watching=HUB.watching)


@phone.post("/c/{code}/offer")
async def offer(code: str, request: Request):
    """The phone's connection note. The reply is the dashboard's note, or null when it did not answer in time."""
    c, body = await _note(code, request)
    sdp = str(body.get("sdp") or "")
    if not sdp.startswith("v=0"):
        raise HTTPException(422, "not understood")
    with HUB.lock:
        c.offers += 1
        n, c.offer, c.answer = c.offers, dict(n=c.offers, sdp=sdp), None
    end = time.monotonic() + ANSWER_S
    while time.monotonic() < end and c.offers == n:
        if c.answer and c.answer["n"] == n:
            return dict(sdp=c.answer["sdp"])
        await asyncio.sleep(0.05)
    with HUB.lock:
        if c.offer and c.offer["n"] == n:
            c.offer = None
    return dict(sdp=None)


@phone.post("/c/{code}/picture")
async def picture(code: str, request: Request, phone: str = ""):
    """One JPEG, while there is no direct video. Only the newest picture is kept."""
    c = _cam(code, request)
    _hold(c, phone[:40])
    data = await _read(request, MAX_PICTURE)
    if data[:3] != b"\xff\xd8\xff":
        raise HTTPException(422, "not a picture")
    c.mode, c.picture, c.pictures = c.mode or "jpeg", data, c.pictures + 1
    return Response(status_code=204)


@phone.post("/c/{code}/leave")
async def leave(code: str, request: Request):
    c, _ = await _note(code, request)
    with HUB.lock:
        c.phone, c.mode, c.offer, c.picture, c.seen = None, "", None, None, time.monotonic()
    return dict(ok=True)
