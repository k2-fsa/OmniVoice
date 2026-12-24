"""Parse subtitle clocks and render a sample-accurate mono track."""

import html
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Parse milliseconds as integers. Floating point duration sums drift on long tracks.
_CLOCK = r"(?:(\d{1,3}):)?([0-5]\d):([0-5]\d)[,.](\d{3})"
_TIMING = re.compile(rf"{_CLOCK}\s*-->\s*{_CLOCK}(?:[ \t]+[^\n]*)?")
_MAX_END = 4 * 3600 * 1000


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str

    @property
    def milliseconds(self):
        return self.end - self.start


class InputError(ValueError):
    """An actionable message safe to display without exposing model internals."""


def _milliseconds(hours, minutes, seconds, fraction):
    return ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(
        fraction
    )


def _decode(raw):
    # Support common Chinese exports without silently dropping any characters.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("gb18030")


_MARKUP_START = re.compile(r"<|\{\\")


def _spoken_text(body):
    # Match the first closing delimiter, including across nested openers.
    # After the last closer, unmatched openers are literal text. Skipping
    # those searches keeps malformed cues linear even with mixed tag types.
    last = {"<": body.rfind(">"), "{": body.rfind("}")}
    parts = []
    cursor = 0
    for marker in _MARKUP_START.finditer(body):
        start = marker.start()
        if cursor <= start < last[body[start]]:
            parts.append(body[cursor:start])
            closer = ">" if body[start] == "<" else "}"
            cursor = body.index(closer, marker.end()) + 1
    parts.append(body[cursor:])
    return html.unescape("".join(parts)).strip()


def parse_subtitles(raw: bytes) -> list[Cue]:
    if len(raw) > 2 * 1024 * 1024:
        raise InputError("字幕文件不能超过 2 MB。")
    try:
        source = _decode(raw).replace("\r\n", "\n").replace("\r", "\n").strip()
    except UnicodeDecodeError as exc:
        raise InputError("无法识别字幕编码，请另存为 UTF-8 后重试。") from exc

    cues = []
    webvtt = source.startswith("WEBVTT")
    # A timing line may follow a numeric SRT counter or a WebVTT identifier.
    # Reject ambiguous blocks rather than speaking a broken timestamp as text.
    for block in re.split(r"\n[ \t]*\n+", source):
        lines = [line.strip() for line in block.strip().splitlines()]
        if (
            webvtt
            and lines
            and (lines[0].split(" ", 1)[0] in {"WEBVTT", "NOTE", "STYLE", "REGION"})
        ):
            if "-->" in block:
                raise InputError("请在字幕头部或注释后留一个空行。")
            continue
        number = len(cues) + 1
        if lines and "-->" not in lines[0]:
            lines.pop(0)
        match = _TIMING.fullmatch(lines[0]) if lines else None
        if not match or block.count("-->") != 1:
            raise InputError(f"第 {number} 条时间码无效，请检查格式和分隔空行。")
        start = _milliseconds(*match.groups()[:4])
        end = _milliseconds(*match.groups()[4:])
        # Styling, speaker labels and inline timestamps are not spoken content.
        text = _spoken_text(" ".join(lines[1:]))
        if not text or end <= start:
            raise InputError(f"第 {number} 条缺少正文或结束时间早于起始时间。")
        if end > _MAX_END or number > 5000 or end - start > 120000 or len(text) > 1000:
            raise InputError(
                f"第 {number} 条超出限制。最多 4 小时、5000 条，每条最多 120 秒、1000 字。"
            )
        cues.append(Cue(start, end, text))
    if not cues:
        raise InputError("未找到有效字幕，请选择 SRT 或 VTT 文件。")
    return sorted(cues, key=lambda cue: cue.start)


def _fit(samples, frames):
    """Keep the whole utterance, including the last word, inside its window."""
    if not samples.size or not np.isfinite(samples).all() or not samples.any():
        raise InputError("未生成有效语音，请检查字幕内容和时长。")
    if len(samples) == frames:
        return samples
    # The model rounds down to whole codec frames. Pad small shortfalls with
    # silence. Long, chunked utterances may need pitch-preserving time scaling.
    if abs(len(samples) - frames) > max(2048, frames * 0.02) and len(samples) >= 2048:
        import librosa

        samples = librosa.effects.time_stretch(samples, rate=len(samples) / frames)
    if len(samples) > frames:
        # Only a residual adjustment after stretching or codec rounding.
        from scipy.signal import resample

        return resample(samples, frames)
    return np.pad(samples, (0, frames - len(samples)))


def _batch_indices(cues, pending, limit):
    """Group nearby durations without padding short clips to a long outlier."""
    # Model tensors are padded to the longest item, so charge that duration
    # for every row. An unusually long cue can still run on its own.
    first = cues[pending[0]].milliseconds
    batch = []
    for index in pending[:limit]:
        duration = cues[index].milliseconds
        if batch and (duration > first * 1.5 or duration * (len(batch) + 1) > 48000):
            break
        batch.append(index)
    return batch


def _generate_batch(cues, indices, synthesize):
    # Keep texts and target lengths in the same permutation. Missing audio
    # must fail the batch instead of shifting later lines onto other cues.
    audio = synthesize(
        [cues[i].text for i in indices],
        [cues[i].milliseconds / 1000 for i in indices],
    )
    if len(audio) != len(indices):
        raise InputError("返回的语音数量与字幕不一致。")
    return audio


def _render_batches(cues, pending, synthesize, limit, mix, progress):
    # Use short batches first. Positions in the track always come from the
    # original cue, never from the completion order or an accumulated length.
    if limit > 1:
        pending.sort(key=lambda i: cues[i].milliseconds)
    restored = len(cues) - len(pending)
    done = restored
    while pending:
        indices = _batch_indices(cues, pending, limit)
        progress(done, len(cues), len(indices), restored)
        try:
            outputs = _generate_batch(cues, indices, synthesize)
        except Exception as exc:
            if len(indices) == 1:
                _cue_failure(indices[0], exc)
            # MPS can report allocation failures as ordinary RuntimeError.
            # Leave the exception scope before retrying to release tensors
            # retained by its traceback. Keep the lower limit for this job.
            limit = len(indices) // 2
            logger.warning(
                "Subtitle batch of %d failed (%s), reducing limit to %d",
                len(indices),
                type(exc).__name__,
                limit,
            )
            continue

        # Save all valid clips first. An unsuccessful retry must not lose
        # usable clips later in this batch when the job is resumed.
        retry = []
        for index, samples in zip(indices, outputs):
            try:
                mix(index, samples)
            except InputError:
                retry.append(index)
            except Exception as exc:
                _cue_failure(index, exc)
        for index in retry:
            logger.warning("Retrying invalid subtitle audio at cue %d", index + 1)
            try:
                mix(index, _generate_batch(cues, [index], synthesize)[0])
            except Exception as exc:
                _cue_failure(index, exc)
        done += len(indices)
        del pending[: len(indices)]
    progress(done, len(cues), 0, restored)


def _cue_failure(index, exc):
    logger.exception("Subtitle synthesis failed at cue %d", index + 1)
    raise InputError(f"第 {index + 1} 条配音失败，请检查文本和时间范围。") from exc


def render_timeline(
    path: Path,
    cues: list[Cue],
    rate: int,
    synthesize,
    progress,
    batch_size=1,
    cache=None,
):
    # File-backed float mixing avoids holding a multi-hour recording in RAM.
    # Each cue uses two absolute sample positions, including overlapping cues.
    scratch = path.with_suffix(".raw")
    length = max(cue.end for cue in cues) * rate // 1000
    track = np.memmap(scratch, mode="w+", dtype="float32", shape=(length,))
    logger.info(
        "Rendering %d cues into %d frames (batch limit %d)",
        len(cues),
        length,
        batch_size,
    )

    # Use sample offsets throughout, including the resume path. Views of the
    # memory map stay local so cleanup can release the file before unlinking.
    def window(index):
        cue = cues[index]
        return track[cue.start * rate // 1000 : cue.end * rate // 1000]

    def restore(index):
        if cache is None:
            return False
        saved = cache / str(index)
        target = window(index)
        if not saved.is_file() or saved.stat().st_size != target.nbytes:
            return False
        audio = np.fromfile(saved, dtype="float32")
        if not np.isfinite(audio).all() or not audio.any():
            logger.warning("Ignoring invalid cached audio at cue %d", index + 1)
            return False
        target += audio
        return True

    def mix(index, samples):
        target = window(index)
        fitted = _fit(samples, len(target)).astype("float32", copy=False)
        if cache is not None:
            # Save only the individual voice, never the mixed window, so
            # overlapping cues cannot be counted twice after a restart.
            part = cache / "pending"
            fitted.tofile(part)
            part.replace(cache / str(index))
        target += fitted

    try:
        pending = [i for i in range(len(cues)) if not restore(i)]
        if len(pending) < len(cues):
            logger.info("Restored %d subtitle cues", len(cues) - len(pending))
        _render_batches(cues, pending, synthesize, batch_size, mix, progress)

        # Scale only when the mixed signal would clip. Silent gaps stay zero.
        block_size = 30 * rate
        offsets = range(0, length, block_size)
        peak = max(float(np.abs(track[i : i + block_size]).max()) for i in offsets)
        with sf.SoundFile(path, "w", rate, 1, subtype="PCM_16") as output:
            for i in offsets:
                output.write(track[i : i + block_size] / max(1, peak))
    finally:
        track = None
        scratch.unlink(missing_ok=True)
