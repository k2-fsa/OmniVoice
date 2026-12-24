"""Authenticated HTTP boundary for the local OmniVoice studio."""

import asyncio
import hashlib
import json
import logging
import os
import secrets
import subprocess
import tempfile
import time
from collections import OrderedDict, deque
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette._utils import get_route_path
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from omnivoice.cli.studio import (
    AUDIO,
    HISTORY,
    VOICES,
    Settings,
    Studio,
    seekable_input,
)
from omnivoice.cli.timeline import InputError, parse_subtitles

logger = logging.getLogger(__name__)
ASSETS = Path(__file__).with_name("studio_ui")
COOKIE = "omnivoice_session"
SESSION_SECONDS = 12 * 3600
PUBLIC = {"/", "/studio.js", "/studio.css", "/login", "/setup"}
ITERATIONS = 600_000
# Only the explicit media extraction route accepts video-sized requests.
# The returned mono PCM uses the same 24 kHz grid as the browser editor.
SOURCE_LIMIT = 1024**3
CLIP_RATE = 24000
SOURCE_SECONDS = 3600


class LimitedFormRoute(APIRoute):
    """Enforce the request budget on the stream that feeds FastAPI's parser."""

    def get_route_handler(self):
        handler = super().get_route_handler()
        # Only extraction accepts video-sized uploads. Authentication forms
        # need space for short text fields and the multipart envelope only.
        limit = {
            "/setup": 16 * 1024,
            "/login": 16 * 1024,
            "/extract": SOURCE_LIMIT + 1024**2,
        }.get(self.path, 28 * 1024**2)

        async def limited(request):
            if request.method != "POST" or self.path == "/logout":
                return await handler(request)

            size = request.headers.get("content-length", "")
            message = "上传内容过大，请减小文件后重试。"
            if size and (
                not size.isascii()
                or not size.isdecimal()
                or len(size) > 10
                or int(size) > limit
            ):
                return _error(message, 413)
            remaining = limit

            async def receive():
                nonlocal remaining
                event = await request.receive()
                remaining -= len(event.get("body", b""))
                if remaining < 0:
                    # Starlette closes partial upload spools on this exception.
                    # Never feed the oversized chunk to the form parser.
                    raise MultiPartException(message)
                return event

            try:
                return await handler(Request(request.scope, receive))
            except HTTPException:
                # Starlette maps multipart failures to 400. Restore 413 only
                # for this reader's limit, preserving other parser errors.
                if remaining < 0:
                    return _error(message, 413)
                raise

        return limited


def _publish(path, content):
    # Link only a fully written, owner-only file. Concurrent initializations
    # across processes cannot replace an account that has already been claimed.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(content.encode("utf-8"))
            temp.flush()
            os.fsync(temp.fileno())
            os.link(name, path)
        finally:
            temp.close()
            name.unlink(missing_ok=True)


def _digest(secret, salt, iterations):
    # Keep the cost with the salt so later releases can raise it independently.
    return hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, iterations).hex()


class Account:
    """One persistent owner per studio. Missing or damaged credentials never
    fall back to a default password.
    """

    def __init__(self, root):
        self.path = root / "account.json"
        self.code_path = root / "setup-code.txt"
        if self.pending:
            # A forwarder can present a loopback address for a remote browser.
            # Require proof of host access on every first setup, even locally.
            try:
                _publish(self.code_path, secrets.token_hex(8) + "\n")
            except FileExistsError:
                logger.debug("Reusing pending studio setup code")
            logger.info("Studio awaiting setup. Setup code file: %s", self.code_path)

    @property
    def pending(self):
        return not self.path.exists()

    def accepts_code(self, code):
        if not self.pending or not code:
            return False
        try:
            expected = self.code_path.read_bytes().strip()
        except FileNotFoundError:
            return False
        return bool(expected) and secrets.compare_digest(
            code.strip().encode(), expected
        )

    def create(self, username, secret):
        salt = secrets.token_bytes(16)
        record = {
            "username": username,
            "salt": salt.hex(),
            "iterations": ITERATIONS,
            "digest": _digest(secret, salt, ITERATIONS),
        }
        _publish(self.path, json.dumps(record, ensure_ascii=False) + "\n")
        # Activation is gated by the account's existence even if cleanup fails.
        try:
            self.code_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove expired setup code", exc_info=True)
        logger.info("Studio owner account created")

    def verify(self, username, secret):
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            salt = bytes.fromhex(record["salt"])
            actual = _digest(secret, salt, record["iterations"])
            return (
                secrets.compare_digest(actual, record["digest"])
                and username == record["username"]
            )
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            logger.exception("Cannot read studio credentials")
            return False


def _error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


def _settings(raw):
    try:
        return Settings.model_validate_json(raw)
    except ValidationError as exc:
        raise InputError("生成参数无效，请检查文本长度、语速和时长。") from exc


async def _subtitle(upload):
    name = upload.filename or ""
    if Path(name).suffix.lower() not in {".srt", ".vtt"}:
        raise InputError("请选择 SRT 或 VTT 字幕。")
    return name, await upload.read(2 * 1024 * 1024 + 1)


def _extract_pcm(source):
    """Decode the first audio track without persisting the source or a voice.

    The editor needs the full sample grid, including audio beyond the model's
    reference limit. Return little-endian signed 16-bit mono samples without
    container headers. The chosen interval goes through prepare_reference
    on submission, including the normal duration and silence checks.
    """
    # UploadFile provides a seekable spool for MP4 files with trailing indexes.
    # Only inherited descriptors are accessible, never local paths or URLs
    # embedded in an uploaded playlist. No video frames need to be decoded.
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *seekable_input(),
        # Map the first audio stream even if another is marked default.
        "-map",
        "0:a:0",
        # Decode past the limit to distinguish an exact fit from truncation.
        "-t",
        str(SOURCE_SECONDS + 1),
        "-ac",
        "1",
        "-ar",
        str(CLIP_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        # Bound decoded size independently of the compressed upload. Keep
        # intermediate PCM off the heap and reject overlong tracks explicitly
        # rather than presenting a silently truncated selection.
        with tempfile.TemporaryFile() as pcm:
            # Passing the upload as stdin forces in-memory spools to roll
            # over to a seekable descriptor. No filename leaves this process.
            subprocess.run(
                command,
                stdin=source,
                stdout=pcm,
                stderr=subprocess.DEVNULL,
                timeout=180,
                check=True,
            )
            # The child shares the output descriptor's offset. Check its
            # final position before allocating the response body.
            size = pcm.tell()
            if size > SOURCE_SECONDS * CLIP_RATE * 2:
                raise InputError("音频超过 1 小时，请先截取需要的部分。")
            if not size:
                raise InputError("未找到可用音轨，请选择有声音的文件。")
            logger.info("Extracted %.2f seconds for selection", size / (2 * CLIP_RATE))
            pcm.seek(0)
            return pcm.read()
    except FileNotFoundError as exc:
        raise InputError("未找到 FFmpeg，请安装后重试。") from exc
    except subprocess.TimeoutExpired as exc:
        logger.warning("Media extraction timed out")
        raise InputError("提取超时，请缩短文件后重试。") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning("Media extraction failed: %s", type(exc).__name__)
        raise InputError("无法提取音频，请确认文件完整且包含音轨。") from exc


def build_studio(
    model, languages, categories, root=None, root_path="", *, secure_cookies=False
):
    root = root or Path.home() / ".omnivoice" / "studio"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    owner = Account(root)
    auth_lock = asyncio.Lock()
    extract_lock = asyncio.Lock()
    studio = Studio(model, root)
    app = FastAPI(openapi_url=None, root_path=root_path or "")
    app.router.route_class = LimitedFormRoute
    # Session IDs are random, revocable and invalidated on process restart.
    # Access to both collections and to byte-range requests uses the same gate.
    sessions = {}
    attempts = OrderedDict()

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        # Match the router's path even when mounted below a proxy prefix.
        path = get_route_path(request.scope)
        token = request.cookies.get(COOKIE)
        if path not in PUBLIC and sessions.get(token, 0) <= time.monotonic():
            return _error("请登录后继续。", 401)
        # Browser cross-origin forms cannot attach the custom header. No
        # cross-origin preflight is granted, including on the login endpoint.
        if request.method not in {"GET", "HEAD"}:
            if request.headers.get("x-omnivoice") != "studio":
                return _error("请求来源无效。", 403)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'",
            }
        )
        return response

    @app.exception_handler(InputError)
    async def invalid_input(request, exc):
        return _error(str(exc))

    @app.exception_handler(RequestValidationError)
    async def invalid_form(request, exc):
        # Avoid echoing raw uploads or credentials in validation responses.
        return _error("请检查输入内容是否完整。")

    @app.get("/")
    async def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/studio.css")
    async def style():
        return FileResponse(ASSETS / "studio.css")

    @app.get("/studio.js")
    async def script():
        return FileResponse(ASSETS / "studio.js")

    @app.get("/login")
    async def session(request: Request):
        # Only publish which form to show, never the username or setup code.
        return {
            "authenticated": sessions.get(request.cookies.get(COOKIE), 0)
            > time.monotonic(),
            "setup": owner.pending,
            "needsCode": owner.pending,
        }

    def failures(request):
        # Use the transport peer provided by the ASGI server, never arbitrary
        # forwarded headers. Bound memory even with many distinct clients.
        peer = request.client.host if request.client else None
        recent = attempts.pop(peer, deque(maxlen=8))
        attempts[peer] = recent
        if len(attempts) > 1024:
            attempts.popitem(last=False)
        cutoff = time.monotonic() - 60
        while recent and recent[0] <= cutoff:
            recent.popleft()
        return recent

    def open_session(request):
        now = time.monotonic()
        failures(request).clear()
        for old in list(sessions):
            if sessions[old] <= now or old == request.cookies.get(COOKIE):
                del sessions[old]
        token = secrets.token_urlsafe(32)
        sessions[token] = now + SESSION_SECONDS
        response = JSONResponse({"ok": True})
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            # A public HTTPS tunnel terminates TLS before the local hop.
            # Protect its cookie without trusting client-supplied headers.
            secure=secure_cookies or request.url.scheme == "https",
        )
        logger.info("Studio login successful")
        return response

    @app.post("/setup")
    async def setup(
        request: Request,
        username: str = Form(),
        secret: str = Form(),
        confirm: str = Form(),
        code: str = Form(""),
    ):
        username = username.strip()
        conflict = "账号已设置，请刷新页面后登录。"
        async with auth_lock:
            if not owner.pending:
                return _error(conflict, 409)
            recent = failures(request)
            if len(recent) >= recent.maxlen:
                return _error("尝试次数过多，请稍后再试。", 429)
            if not owner.accepts_code(code):
                recent.append(time.monotonic())
                logger.warning("Studio setup rejected")
                return _error("设置码无效，请检查后重试。", 403)
            if not username.isprintable() or not 1 <= len(username) <= 64:
                return _error("请输入 1 至 64 个字符的账号。")
            if len(secret.strip()) < 12 or len(secret) > 256:
                return _error("密码长度应为 12 至 256 个字符。")
            if secret != confirm:
                return _error("两次输入的密码不一致。")
            # Expensive password derivation must not stall playback or polling.
            try:
                await asyncio.to_thread(owner.create, username, secret)
            except FileExistsError:
                return _error(conflict, 409)
            except OSError:
                logger.exception("Cannot save studio account")
                return _error("保存账号失败，请检查存储权限后重试。", 500)
            return open_session(request)

    @app.post("/login")
    async def login(request: Request, username: str = Form(), secret: str = Form()):
        async with auth_lock:
            if owner.pending:
                return _error("请先设置账号和密码。", 409)
            recent = failures(request)
            if len(recent) >= recent.maxlen:
                return _error("尝试次数过多，请稍后再试。", 429)
            if len(secret) > 256 or not await asyncio.to_thread(
                owner.verify, username.strip(), secret
            ):
                recent.append(time.monotonic())
                logger.warning("Studio login rejected")
                return _error("账号或密码错误。", 401)
            return open_session(request)

    @app.post("/logout")
    async def logout(request: Request):
        sessions.pop(request.cookies.get(COOKIE), None)
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        logger.info("Studio session closed")
        return response

    @app.get("/library")
    def library():
        return {
            "voices": studio.entries(VOICES),
            "history": studio.entries(HISTORY),
            "languages": languages,
            "categories": categories,
        }

    @app.get("/job")
    def job(job_id: str | None = None):
        result = studio.status(job_id)
        if job_id is not None and not result:
            return _error("未找到该任务，请先检查语音库或历史记录。", 404)
        return result

    @app.post("/extract")
    async def extract(source: UploadFile = File()):
        # Enforce the file limit independently from the larger form limit.
        # The request owns the spool until the worker thread returns.
        if source.size is None or source.size > SOURCE_LIMIT:
            return _error("请选择不超过 1 GB 的音频或视频。", 413)
        # Avoid competing decoders and leave the inference queue available.
        if extract_lock.locked():
            return _error("正在提取其他音频，请稍后重试。", 409)
        async with extract_lock:
            pcm = await asyncio.to_thread(_extract_pcm, source.file)
            return Response(pcm, media_type="application/octet-stream")

    @app.post("/voices")
    async def add_voice(
        name: str = Form(),
        audio: UploadFile = File(),
        options: str = Form("{}"),
        job_id: str | None = Form(None),
    ):
        return studio.submit(
            VOICES, name.strip(), await audio.read(), _settings(options), job_id=job_id
        )

    @app.post("/preview")
    async def preview(subtitle: UploadFile = File()):
        # Preview and rendering share a parser; timestamps shown are the ones used.
        _, raw = await _subtitle(subtitle)
        return await asyncio.to_thread(parse_subtitles, raw)

    @app.post("/generate")
    async def generate(
        options: str = Form(),
        audio: UploadFile | None = None,
        subtitle: UploadFile | None = None,
        job_id: str | None = Form(None),
    ):
        settings = _settings(options)
        if settings.voice:
            studio.folder(VOICES, settings.voice)
        raw = await audio.read() if audio else None
        subs = await _subtitle(subtitle) if subtitle else None
        return studio.submit(HISTORY, settings, raw, subs, job_id=job_id)

    @app.head("/media/{group}/{key}")
    @app.get("/media/{group}/{key}")
    def media(group: str, key: str, download: bool = False):
        # Only the fixed WAV file can leave a record. Prompt tensors, credentials
        # and metadata are never under a static mount or Gradio file route.
        path = studio.folder(group, key) / AUDIO
        filename = f"OmniVoice-{key[:10]}.wav" if download else None
        return FileResponse(path, media_type="audio/wav", filename=filename)

    @app.delete("/media/{group}/{key}")
    def delete(group: str, key: str):
        studio.delete(group, key)
        return {"ok": True}

    return app
