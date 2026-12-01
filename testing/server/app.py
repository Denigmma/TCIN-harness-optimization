"""FastAPI entry point for the blinded TCIN pilot."""

import asyncio
import contextlib
import hashlib
import hmac
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .files import prepare_file
from .render import render_answer
from .runtime import ISSUES, Runtime
from .store import Store

STATIC = Path(__file__).parent / "static"
COOKIE = "tcin_participant"
BODY_LIMIT = 9_000_000


class RequestGuard:
    """Bound incoming requests and enforce same-origin browser writes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "DELETE"}:
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin", b"").decode("latin1")
        if origin and urlsplit(origin).netloc != headers.get(b"host", b"").decode(
            "latin1"
        ):
            return await JSONResponse({"detail": "Недопустимый источник."}, 403)(
                scope, receive, send
            )
        if headers.get(b"content-type", b"").split(b";")[0] != b"application/json":
            return await JSONResponse({"detail": "Нужен формат JSON."}, 415)(
                scope, receive, send
            )
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            if len(body) + len(event["body"]) > BODY_LIMIT:
                return await JSONResponse({"detail": "Слишком большой запрос."}, 413)(
                    scope, receive, send
                )
            body.extend(event["body"])
            if not event.get("more_body"):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        return await self.app(scope, replay, send)


class Login(BaseModel):
    name: str = Field(min_length=2, max_length=48)
    consent: bool
    recovery: str = Field(default="", max_length=96)


class Selection(BaseModel):
    actor: str = Field(max_length=150)
    harness: str = Field(max_length=64)
    advisor: str = Field(max_length=128)


class Attachment(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    body: str = Field(min_length=1, max_length=4_194_304)


class Turn(BaseModel):
    request_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{8,80}$")
    message: str = Field(max_length=12000)
    files: list[Attachment] = Field(default_factory=list, max_length=2)


class Vote(BaseModel):
    seq: int = Field(ge=5, le=10)
    winner: str = Field(pattern=r"^(a|b|tie)$")
    tags: dict[str, list[str]] = Field(default_factory=dict)
    note: str = Field(default="", max_length=1500)


def create_app(database=None, runtime=None):
    """Build the pilot with an injectable database and branch runner for tests."""
    app = FastAPI(title="TCIN · Панель исследования", docs_url=None, redoc_url=None)
    store = Store(
        database
        or os.getenv("TCIN_PILOT_DB", Path(__file__).parent / "storage/pilot.sqlite3")
    )
    runtime = runtime or Runtime()
    invite = os.getenv("TCIN_PILOT_INVITE")
    admission = (
        hmac.new(invite.encode(), b"tcin-pilot", hashlib.sha256).hexdigest()
        if invite
        else None
    )
    app.add_middleware(RequestGuard)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def headers(request, call_next):
        if (
            admission
            and request.url.path.startswith("/api/")
            and not hmac.compare_digest(
                request.cookies.get("tcin_admission", "").encode(), admission.encode()
            )
        ):
            return JSONResponse(
                {"detail": "Откройте ссылку-приглашение от организатора."}, 403
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = (
            "no-store" if request.url.path.startswith("/api") else "no-cache"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    def participant(request: Request):
        return store.identify(request.cookies.get(COOKIE, ""))

    logged_in = Depends(participant)

    def detail(uid, chat):
        result = store.inspect(uid, chat)
        for turn in result["turns"]:
            for side in ("a", "b"):
                if turn[side] is not None:
                    turn[side] = render_answer(turn[side])
        return result

    @app.get("/health")
    def health():
        return {"status": "ok", "instance": os.getenv("TCIN_PILOT_INSTANCE")}

    @app.get("/join/{token}", include_in_schema=False)
    def join(token: str, request: Request):
        if not invite or not hmac.compare_digest(token.encode(), invite.encode()):
            raise HTTPException(404)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(
            "tcin_admission",
            admission,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
        return response

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.post("/api/login")
    def login(data: Login, request: Request, response: Response):
        if not data.consent:
            raise HTTPException(
                422, "Для участия требуется согласие на запись диалога."
            )
        name = data.name.strip()
        if len(name) < 2 or not name.isprintable():
            raise HTTPException(
                422, "Имя должно содержать от 2 до 48 печатных символов."
            )
        token, key = store.login(name, data.recovery.strip())
        response.set_cookie(
            COOKIE,
            token,
            max_age=90 * 86400,
            samesite="strict",
            httponly=True,
            secure=request.url.scheme == "https",
        )
        return {"recovery": key}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        store.logout(request.cookies.get(COOKIE, ""))
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(user=logged_in):
        return {
            "name": user["name"],
            "chats": store.list_chats(user["id"]),
            "catalog": runtime.catalog(),
        }

    @app.post("/api/chats")
    def start(data: Selection, user=logged_in):
        cfg = runtime.catalog()
        for value, group in (
            (data.actor, "actors"),
            (data.harness, "harnesses"),
            (data.advisor, "advisors"),
        ):
            if value not in {r["id"] for r in cfg[group]}:
                raise HTTPException(422, "Эта конфигурация недоступна.")
        from tcin_harness.actors import supports_actor

        if not supports_actor(data.harness, data.actor, cfg):
            raise HTTPException(422, "Эта модель не поддерживается выбранным харнесом.")
        if data.actor != "offline-scripted" and data.advisor == "demo":
            raise HTTPException(
                422, "Для теста через OpenRouter выберите обученную TCIN."
            )
        return {
            "id": store.create_chat(user["id"], data.actor, data.harness, data.advisor)
        }

    @app.get("/api/chats/{chat}")
    def inspect(chat: str, user=logged_in):
        return detail(user["id"], chat)

    async def execute(uid, chat, claim):
        if claim is None:
            return detail(uid, chat)
        cfg, seq, lease, jobs, prompt, files = claim

        async def run(side, previous):
            result = await asyncio.to_thread(
                runtime.run,
                actor_id=cfg["actor"],
                harness_id=cfg["harness"],
                advisor=cfg["advisor"] if side == cfg["active_side"] else None,
                attachments=files,
                message=prompt,
                **previous,
            )
            if (
                not isinstance(result.get("answer"), str)
                or not result["answer"].strip()
            ):
                raise ValueError("Empty branch response")
            store.record(chat, seq, lease, side, result)

        async def heartbeat():
            while True:
                await asyncio.sleep(30)
                store.heartbeat(chat, seq, lease)

        renewal = asyncio.create_task(heartbeat())
        failed = True
        try:
            results = await asyncio.gather(
                *(run(s, p) for s, p in jobs.items()), return_exceptions=True
            )
            failed = any(isinstance(result, BaseException) for result in results)
            for side, result in zip(jobs, results, strict=True):
                if isinstance(result, BaseException):
                    store.failed(chat, seq, lease, side, result)
                    logging.getLogger(__name__).warning(
                        "Pilot branch failed on chat %s turn %s (%s)",
                        chat,
                        seq,
                        type(result).__name__,
                    )
        finally:
            renewal.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renewal
            store.release(
                chat,
                seq,
                lease,
                "Один из ответов не получен. Повторите запрос." if failed else None,
            )
        return detail(uid, chat)

    @app.post("/api/chats/{chat}/turns")
    async def turn(chat: str, data: Turn, user=logged_in):
        with store.connect() as db:
            cfg = store.owned(db, user["id"], chat)
        prompt = data.message.strip()
        if not prompt and not data.files:
            raise HTTPException(422, "Добавьте сообщение или файл.")
        try:
            files = [
                await asyncio.to_thread(prepare_file, f.name, f.body)
                for f in data.files
            ]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if any("data_url" in f for f in files):
            actor = next(
                (x for x in runtime.catalog()["actors"] if x["id"] == cfg["actor"]), {}
            )
            if "image" not in actor.get("input_modalities", []):
                raise HTTPException(
                    422,
                    "Эта модель принимает только текст. Выберите модель с поддержкой изображений.",
                )
        claim = store.claim(user["id"], chat, data.request_id, prompt, files)
        return await execute(user["id"], chat, claim)

    @app.post("/api/chats/{chat}/turns/{request_id}/retry")
    async def retry(chat: str, request_id: str, user=logged_in):
        return await execute(
            user["id"],
            chat,
            store.claim(user["id"], chat, request_id, "", [], retry=True),
        )

    @app.post("/api/chats/{chat}/votes")
    def vote(chat: str, data: Vote, user=logged_in):
        if set(data.tags) - {"a", "b"} or any(
            set(tags) - set(ISSUES) for tags in data.tags.values()
        ):
            raise HTTPException(422, "Неизвестный критерий.")
        store.vote(user["id"], chat, data.seq, data.winner, data.tags, data.note)
        return {"ok": True}

    return app


app = create_app()
