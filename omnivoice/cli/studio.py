"""Local, single-owner voice library and durable synthesis results."""

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from omnivoice import OmniVoiceGenerationConfig, VoiceClonePrompt
from omnivoice.cli.timeline import InputError, parse_subtitles, render_timeline

logger = logging.getLogger(__name__)
AUDIO = "audio.wav"
PROMPT = "prompt.pt"
META = "info.json"
VOICES = "voices"
HISTORY = "history"
MISSING = "记录不存在或已删除。"


class Settings(BaseModel):
    # An empty voice selects voice design. Uploaded references are transient
    # unless the user explicitly adds them to the library.
    voice: str = Field(default="", max_length=32)
    language: str = Field(default="", max_length=100)
    text: str = Field(default="", max_length=5000)
    transcript: str = Field(default="", max_length=2000)
    instruct: str = Field(default="", max_length=300)
    speed: float = Field(default=1, ge=0.5, le=1.5)
    duration: float | None = Field(default=None, gt=0, le=600)
    # Zero lets the scheduler choose a limit. Explicit limits still respect
    # the duration budget for long cues and the device's available memory.
    batch_size: Literal[0, 1, 2, 4, 8, 16] = 0
    steps: int = Field(default=32, ge=4, le=64)
    guidance: float = Field(default=2, ge=0, le=4)
    denoise: bool = True
    preprocess: bool = True
    postprocess: bool = True


@lru_cache(maxsize=1)
def _input_protocols():
    # Some distributions omit fd even when FFmpeg itself is installed.
    # Check input support specifically, since the output list can differ.
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-protocols"],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise InputError("未找到 FFmpeg，请安装后重试。") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Cannot query FFmpeg protocols: %s", type(exc).__name__)
        raise InputError("无法检查 FFmpeg 支持的协议，请检查安装。") from exc
    return frozenset(result.stdout.partition(b"Output:")[0].split())


def seekable_input():
    # Keep nested playlist references away from local files and network URLs.
    # A cache over the bounded stdin stream permits backward seeks to packets
    # preceding a trailing index, including on FFmpeg builds without fd.
    protocols = _input_protocols()
    if b"fd" in protocols:
        return ["-protocol_whitelist", "fd", "-i", "fd:"]
    if {b"cache", b"pipe"} <= protocols:
        return [
            "-protocol_whitelist",
            "cache,pipe",
            "-read_ahead_limit",
            "-1",
            "-i",
            "cache:pipe:0",
        ]
    raise InputError("请安装支持 fd 或同时支持 cache 和 pipe 协议的 FFmpeg。")


def prepare_reference(raw, path, rate):
    if not raw or len(raw) > 25 * 1024 * 1024:
        raise InputError("请选择不超过 25 MB 的参考音频。")

    # M4A may place the sample index after the audio data. FFmpeg must be
    # able to seek back to the first packet, even without a filename on upload.
    seekable = raw[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    try:
        # Both seekable readers consume stdin. Other formats stay in memory.
        source_args = (
            seekable_input()
            if seekable
            else ["-protocol_whitelist", "pipe", "-i", "pipe:0"]
        )
        with tempfile.TemporaryFile() if seekable else nullcontext() as source:
            if source is not None:
                source.write(raw)
                source.seek(0)
                logger.debug("Decoding seekable audio reference (%d bytes)", len(raw))
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    *source_args,
                    "-t",
                    "60.1",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(rate),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                stdin=source,
                input=None if seekable else raw,
                capture_output=True,
                timeout=30,
                check=True,
            )
    except FileNotFoundError as exc:
        raise InputError("未找到 FFmpeg，请安装后重试。") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("Reference decoding failed: %s", type(exc).__name__)
        raise InputError("无法读取参考音频，请尝试使用 WAV 文件。") from exc
    # A demuxer can return success without emitting a single audio packet.
    if not result.stdout:
        logger.warning("FFmpeg returned no reference audio samples")
        raise InputError("未能解码音频，请检查文件是否完整。")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not rate <= len(samples) <= rate * 60:
        raise InputError("参考音频应为 1 至 60 秒，建议选择 3 至 10 秒的清晰人声。")
    if not np.isfinite(samples).all() or np.abs(samples).max() < 0.001:
        raise InputError("未检测到有效声音，请更换参考音频。")
    sf.write(path, samples, rate)


class Studio:
    """One model, one active job. Polling and playback never wait on inference."""

    def __init__(self, model, root: Path):
        self.model = model
        self.root = root
        self.rate = model.sampling_rate
        self.lock = threading.Lock()
        self.job = {}
        # Retain only small terminal snapshots. A slower tab must still see
        # its own result after a different tab starts the next job.
        self.finished = {}
        for group in (VOICES, HISTORY):
            (root / group).mkdir(mode=0o700, parents=True, exist_ok=True)

    def folder(self, group, key):
        # No user-supplied filename is ever resolved against the data root.
        if group not in (VOICES, HISTORY) or not re.fullmatch("[0-9a-f]{32}", key):
            raise InputError(MISSING)
        folder = self.root / group / key
        if not (folder / META).is_file():
            raise InputError(MISSING)
        return folder

    def entries(self, group):
        rows = []
        for path in (self.root / group).glob(f"*/{META}"):
            try:
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                logger.warning("Cannot read entry %s", path.parent.name, exc_info=True)
        return sorted(rows, key=lambda row: row["created"], reverse=True)

    def delete(self, group, key):
        # A running job may still be reading a prompt. Preserve its reference.
        with self.lock:
            if self.job.get("busy") and group == VOICES:
                raise InputError("正在使用语音库，请在生成结束后删除。")
            shutil.rmtree(self.folder(group, key))
        logger.info("Deleted %s entry %s", group, key)

    def submit(self, operation, *args, job_id=None):
        # The browser chooses the correlation ID before upload, so a lost
        # response can be reconciled without resubmitting the audio.
        job_id = job_id or uuid.uuid4().hex
        if not re.fullmatch("[0-9a-f]{32}", job_id):
            raise InputError("任务编号无效。")
        with self.lock:
            if self.job.get("busy"):
                raise InputError("已有任务正在处理，请稍后再试。")
            if job_id in self.finished:
                raise InputError("该任务已提交，请查看处理结果。")
            self.job = {
                "job_id": job_id,
                "busy": True,
                "done": 0,
                "total": 1,
                "group": operation,
            }
            worker = threading.Thread(
                target=self._run, args=(operation, *args), daemon=True
            )
            worker.start()
            return self.job.copy()

    def _run(self, group, *args):
        key = uuid.uuid4().hex
        logger.info("Starting %s job %s", group, key)
        try:
            # A directory rename publishes metadata, audio and prompt together.
            # Failed jobs leave no playable partial file or history item.
            with tempfile.TemporaryDirectory(dir=self.root) as temp:
                folder = Path(temp)
                cache = None
                if group == VOICES:
                    info = self._add_voice(folder, *args)
                else:
                    info, cache = self._generate(folder, *args)
                info.update(
                    id=key,
                    created=time.time(),
                    seconds=sf.info(folder / AUDIO).duration,
                )
                (folder / META).write_text(
                    json.dumps(info, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(folder, self.root / group / key)
            # Only a published history entry supersedes the checkpoints.
            # A cleanup failure cannot invalidate the published recording.
            if cache is not None:
                try:
                    shutil.rmtree(cache)
                except OSError:
                    logger.warning("Cannot remove subtitle cache", exc_info=True)
            result = {"id": key}
            logger.info("Completed %s job %s", group, key)
        except InputError as exc:
            logger.warning("Rejected %s job %s: %s", group, key, exc)
            result = {"error": str(exc)}
        except Exception:
            logger.exception("Failed %s job %s", group, key)
            result = {"error": "处理失败，请检查声音、文本和生成设置后重试。"}
        with self.lock:
            job_id = self.job["job_id"]
            self.job = {"job_id": job_id, "busy": False, "group": group, **result}
            self.finished[job_id] = self.job
            if len(self.finished) > 64:
                del self.finished[next(iter(self.finished))]

    def _prompt(self, path, raw, settings):
        prepare_reference(raw, path, self.rate)
        return self.model.create_voice_clone_prompt(
            ref_audio=str(path),
            ref_text=settings.transcript.strip() or None,
            preprocess_prompt=settings.preprocess,
        )

    def _add_voice(self, folder, name, raw, settings):
        if not name or len(name) > 60:
            raise InputError("请输入不超过 60 字的声音名称。")
        if any(
            row["name"].casefold() == name.casefold() for row in self.entries(VOICES)
        ):
            raise InputError("语音库中已有同名声音，请更换名称。")
        # Persist the model's portable prompt so Whisper runs only on import.
        prompt = self._prompt(folder / AUDIO, raw, settings)
        prompt.save(str(folder / PROMPT))
        return {"name": name, "transcript": prompt.ref_text}

    def _source(self, folder, settings, raw):
        if settings.voice:
            source = self.folder(VOICES, settings.voice)
            info = json.loads((source / META).read_text(encoding="utf-8"))
            return info["name"], VoiceClonePrompt.load(str(source / PROMPT))
        if raw is not None:
            path = folder / "reference.wav"
            prompt = self._prompt(path, raw, settings)
            path.unlink()
            return "临时声音", prompt
        return settings.instruct or "自动选声", None

    def _progress(self, done, count, batch, restored):
        # Track only newly generated cues for ETA. The monotonic clock
        # stays on the host even if the browser refreshes mid-generation.
        with self.lock:
            now = time.monotonic()
            if "batch" not in self.job:
                self.started = now
            self.job.update(done=done, total=count, batch=batch, restored=restored)
            if done > restored:
                seconds = (now - self.started) / (done - restored)
                self.estimated_end = now + seconds * (count - done)

    def status(self, job_id=None):
        with self.lock:
            # Unknown or expired IDs must never fall through to another job.
            if job_id is not None and job_id != self.job.get("job_id"):
                return self.finished.get(job_id, {}).copy()
            result = self.job.copy()
            if "batch" in result:
                now = time.monotonic()
                result["elapsed"] = int(now - self.started)
                if result["done"] > result["restored"] and result["batch"]:
                    result["remaining"] = max(1, round(self.estimated_end - now))
            return result

    def _subtitle_cache(self, settings, raw, source):
        # Keep a single unfinished timeline outside the published library.
        # Changing the batch limit must not invalidate finished lines.
        options = settings.model_dump_json(exclude={"batch_size"})
        identity = getattr(self.model, "name_or_path", "")
        key = hashlib.sha256(f"{identity}:{self.rate}:{options}".encode())
        key.update(hashlib.sha256(raw or b"").digest())
        key.update(source)
        parent = self.root / ".subtitle-work"
        cache = parent / key.hexdigest()
        parent.mkdir(mode=0o700, exist_ok=True)
        for previous in parent.iterdir():
            if previous != cache and re.fullmatch("[0-9a-f]{64}", previous.name):
                shutil.rmtree(previous)
        cache.mkdir(mode=0o700, exist_ok=True)
        return cache

    def _generate(self, folder, settings, raw, subtitle):
        # Validate the whole timeline before encoding or generating any speech.
        cues = parse_subtitles(subtitle[1]) if subtitle else []
        text = settings.text.strip()
        if not cues and not text:
            raise InputError("请输入要合成的文本。")
        name, prompt = self._source(folder, settings, raw)
        config = OmniVoiceGenerationConfig(
            num_step=settings.steps,
            guidance_scale=settings.guidance,
            denoise=settings.denoise,
            preprocess_prompt=settings.preprocess,
            postprocess_output=settings.postprocess,
        )
        if cues:
            # Silence removal and the standard 100 ms edge padding would move
            # speech relative to the subtitle boundary. Retain only a short fade.
            config.postprocess_output = False
            config.pad_duration = 0
            config.fade_duration = 0.005
            # Short subtitle targets often have far fewer tokens than the
            # reference voice. On Apple GPUs avoid padding both to its length.
            device = getattr(self.model, "device", None)
            config.compact_guidance = getattr(device, "type", None) == "mps"

        def synthesize(line, duration):
            return self.model.generate(
                text=line,
                voice_clone_prompt=prompt,
                language=settings.language or None,
                instruct=settings.instruct or None,
                generation_config=config,
                speed=None if duration else settings.speed,
                duration=duration,
            )

        cache = None
        if cues:
            cache = self._subtitle_cache(settings, raw, subtitle[1])
            render_timeline(
                folder / AUDIO,
                cues,
                self.rate,
                synthesize,
                self._progress,
                settings.batch_size or 8,
                cache,
            )
            title = Path(subtitle[0]).stem
        else:
            audio = synthesize(text, settings.duration)[0]
            if not audio.size or not np.isfinite(audio).all() or not audio.any():
                raise InputError("未生成有效语音，请更换文本或声音后重试。")
            sf.write(folder / AUDIO, audio, self.rate)
            title = " ".join(text.split())[:80]
        # Snapshot the name so deleting the voice never invalidates history.
        return {"name": title, "voice": name, "cues": len(cues)}, cache
