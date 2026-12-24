"""Exercise the studio boundary without downloading model weights."""

import asyncio
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from omnivoice.cli import demo
from omnivoice.cli.studio import Settings, Studio, prepare_reference
from omnivoice.cli.studio_web import COOKIE, build_studio
from omnivoice.cli.timeline import Cue, InputError, parse_subtitles, render_timeline
from omnivoice.models.omnivoice import OmniVoice, OmniVoiceGenerationConfig


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is needed for audio imports")
class ReferenceTest(unittest.TestCase):
    def test_extract_video_for_selection(self):
        self._check_video_selection()

    def _check_video_selection(self):
        # Use a real MP4 with the index at the end, a test tone and
        # a second audio track. The editor must reach beyond the voice limit
        # and let the user select speech from the first track only.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=s=32x32:r=1:d=64",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=64",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=880:duration=64",
                    "-map",
                    "0",
                    "-map",
                    "1",
                    "-map",
                    "2",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    str(video),
                ],
                check=True,
            )
            client = TestClient(
                build_studio(SimpleNamespace(sampling_rate=24000), [], {}, root),
                base_url="http://localhost",
                client=("127.0.0.1", 1234),
                headers={"X-OmniVoice": "studio"},
            )
            secret = secrets.token_urlsafe(20)
            credentials = dict(username="owner", secret=secret, confirm=secret)
            credentials["code"] = (root / "setup-code.txt").read_text().strip()
            self.assertEqual(client.post("/setup", data=credentials).status_code, 200)
            # Preview is private even before a voice exists. Check the cache
            # policy on the binary response as well as the login boundary.
            response = client.post("/extract", files={"source": video.read_bytes()})
            self.assertEqual(response.status_code, 200)
            self.assertIn("no-store", response.headers["cache-control"])
            pcm = np.frombuffer(response.content, dtype="<i2")
            self.assertAlmostEqual(pcm.size / 24000, 64, delta=0.05)
            # The strongest bin in a one-second window equals its frequency.
            spectrum = np.abs(np.fft.rfft(pcm[61000 * 24 : 62000 * 24]))
            self.assertEqual(spectrum.argmax(), 440)
            invalid = client.post("/extract", files={"source": b"not media"})
            self.assertEqual(invalid.status_code, 400)
            # A video-sized request must still be refused at the ordinary
            # voice endpoint before multipart parsing or task submission.
            too_large = client.post(
                "/voices", headers={"Content-Length": str(30 << 20)}
            )
            self.assertEqual(too_large.status_code, 413)
            # Neither preview nor failure may publish a voice or run inference.
            self.assertEqual(client.get("/library").json()["voices"], [])
            self.assertEqual(client.get("/job").json(), {})

    @patch("omnivoice.cli.studio._input_protocols", return_value={b"cache", b"pipe"})
    def test_seekable_fallback(self, protocols):
        # Both seekable paths need to read packets before a trailing index.
        # Force the compatibility path even on machines with a newer FFmpeg.
        self._check_trailing_index()
        self._check_video_selection()
        self.assertTrue(protocols.called)

    def test_m4a_trailing_index(self):
        self._check_trailing_index()

    def _check_trailing_index(self):
        # A tiny M4A can fit entirely in the demuxer's input buffer, masking
        # the need to seek. Use enough stereo audio to exceed that buffer.
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "sample.wav"
            output = Path(temp) / "reference.wav"
            rate = 44100
            seconds = 8
            tone = np.sin(2 * np.pi * 440 * np.arange(rate * seconds) / rate)
            sf.write(source, np.column_stack((tone, tone)) * 0.4, rate)
            for codec in ("aac", "alac"):
                with self.subTest(codec=codec):
                    m4a = Path(temp) / f"{codec}.m4a"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(source),
                            "-c:a",
                            codec,
                            str(m4a),
                        ],
                        check=True,
                    )
                    raw = m4a.read_bytes()
                    self.assertGreater(raw.index(b"moov") - raw.index(b"mdat"), 65536)
                    prepare_reference(raw, output, 24000)
                    audio, actual_rate = sf.read(output)
                    self.assertEqual((actual_rate, audio.ndim), (24000, 1))
                    # Allow AAC frame padding but verify both ends are audible.
                    self.assertAlmostEqual(
                        len(audio) / actual_rate, seconds, delta=0.05
                    )
                    for edge in (audio[:2400], audio[-2400:]):
                        self.assertGreater(np.abs(edge).max(), 0.2)


class TimelineTest(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs Apple GPU")
    def test_mps_mixed_lengths(self):
        # Exercise the actual batch construction without model weights.
        # A fully masked padding row can corrupt all audio in a shorter cue.
        model = MagicMock()
        model.device = torch.device("mps")
        model.config = SimpleNamespace(num_audio_codebook=8, audio_mask_id=2)
        model._prepare_inference_inputs.side_effect = [
            {
                "input_ids": torch.ones(1, 8, n, dtype=torch.long),
                "audio_mask": torch.ones(1, n, dtype=torch.bool),
            }
            for n in (7, 9)
        ]
        empty = [None, None]
        task = SimpleNamespace(
            batch_size=2,
            texts=["A", "B"],
            target_lens=[2, 4],
            ref_texts=empty,
            ref_audio_tokens=empty,
            langs=empty,
            instructs=empty,
        )
        widths = []

        def forward(input_ids, audio_mask, attention_mask):
            widths.append(input_ids.size(-1))
            mask = attention_mask.cpu()
            self.assertTrue(mask.any(-1).all())
            # The extra padding must never be visible to real queries.
            self.assertFalse(mask[0, 0, :-2, -2:].any())
            scores = torch.zeros(*input_ids.shape, 3, device=model.device)
            scores[..., 1] = 1
            return SimpleNamespace(logits=scores)

        model.side_effect = forward
        model._predict_tokens_with_scoring.side_effect = lambda c, u, cfg: (
            c.argmax(-1),
            u[..., 1],
        )
        config = OmniVoiceGenerationConfig(
            num_step=1, position_temperature=0, compact_guidance=True
        )
        result = OmniVoice._generate_iterative(model, task, config)
        self.assertEqual(widths, [9, 4])
        self.assertEqual([r.size(-1) for r in result], task.target_lens)
        self.assertTrue(all((r == 1).all() for r in result))

    def test_sample_positions_and_overlaps(self):
        # Out of order, fractional boundaries, a gap and a nested cue whose
        # end is earlier than the end of the enclosing cue.
        source = """WEBVTT

id
00:00.203 --> 00:00.403 align:start
<b>二</b>
行

00:00.101 --> 00:00.151
一

00:00.253 --> 00:00.303
三"""
        cues = parse_subtitles(source.encode("utf-8-sig"))
        self.assertEqual([c.text for c in cues], ["一", "二 行", "三"])

        def synthesize(texts, durations):
            return [
                np.full(round(seconds * 24000), 0.25, dtype=np.float32)
                for seconds in durations
            ]

        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "test.wav"
            render_timeline(wav, cues, 24000, synthesize, lambda *_: None, 8)
            actual, rate = sf.read(wav)
            self.assertEqual(rate, 24000)
            expected = np.zeros(403 * 24)
            expected[101 * 24 : 151 * 24] = 0.25
            expected[203 * 24 :] = 0.25
            expected[253 * 24 : 303 * 24] = 0.5
            np.testing.assert_array_equal(actual, expected)

    def test_batch_order_and_reduction(self):
        # Unequal lengths should be grouped, but every returned voice
        # must land on its own time window, including the first long cue.
        cues = [Cue(0, 300, "5")] + [
            Cue(400 * i, 400 * i + 100, str(i)) for i in range(1, 5)
        ]
        calls, updates = [], []

        def generate(texts, durations):
            calls.append(texts)
            if len(texts) > 2:
                raise RuntimeError("MPS backend out of memory")
            return [
                np.full(round(duration * 1000), int(text) / 8, dtype=np.float32)
                for text, duration in zip(texts, durations)
            ]

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.wav"
            render_timeline(
                path, cues, 1000, generate, lambda *args: updates.append(args), 8
            )
            actual, _ = sf.read(path)
            expected = np.zeros(cues[-1].end)
            for cue in cues:
                expected[cue.start : cue.end] = int(cue.text) / 8
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(calls, [list("1234"), list("12"), list("34"), ["5"]])
            self.assertEqual([row[0] for row in updates], [0, 0, 2, 4, 5])

    def test_resume_after_invalid_audio(self):
        # Recreate the studio after a failed retry. The completed cue must
        # remain reusable even if the owner lowers the batch size.
        calls = []

        def generate(text, duration, **kwargs):
            calls.append(text)
            return [
                np.full(100, 0 if t == "B" and len(calls) <= 2 else 0.25) for t in text
            ]

        source = (
            "1\n00:00:00,000 --> 00:00:00,100\nA\n\n2\n00:00:00,050 --> 00:00:00,150\nB"
        ).encode()
        subtitle = ("test.srt", source)
        model = SimpleNamespace(sampling_rate=1000, generate=generate)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            studio = Studio(model, root)
            with self.assertLogs("omnivoice.cli.timeline", "WARNING"):
                with self.assertRaisesRegex(InputError, "第 2 条"):
                    studio._generate(root, Settings(), None, subtitle)
            self.assertFalse((root / "audio.wav").exists())
            self.assertFalse((root / "audio.raw").exists())
            studio = Studio(model, root)
            _, cache = studio._generate(root, Settings(batch_size=1), None, subtitle)
            self.assertEqual(calls, [["A", "B"], ["B"], ["B"]])
            self.assertEqual(studio.status()["restored"], 1)
            # Cached clips must not include the mixed, overlapping window.
            actual, _ = sf.read(root / "audio.wav")
            np.testing.assert_array_equal(actual, np.repeat([0.25, 0.5, 0.25], 50))
            # The staged track is not yet visible in history. Both clips
            # must still be available if publication is interrupted here.
            self.assertEqual({item.name for item in cache.iterdir()}, {"0", "1"})

    def test_cache_identity(self):
        # Reusing a different voice or changed script would publish the
        # wrong speech, even when every cue duration is identical.
        with tempfile.TemporaryDirectory() as temp:
            studio = Studio(SimpleNamespace(sampling_rate=24000), Path(temp))
            first = studio._subtitle_cache(Settings(), b"voice", b"first")
            second = studio._subtitle_cache(Settings(), b"voice", b"second")
            self.assertNotEqual(first, second)
            self.assertFalse(first.exists())
            self.assertNotEqual(
                second, studio._subtitle_cache(Settings(), b"other", b"second")
            )

    def test_publish_retry_and_job_identity(self):
        # Run synchronously so we can inspect the exact boundary between
        # publishing a recording and accepting a new request from another tab.
        with tempfile.TemporaryDirectory() as temp:
            model = SimpleNamespace(
                sampling_rate=24000, generate=MagicMock(return_value=[np.ones(24000)])
            )
            studio = Studio(model, Path(temp))
            subtitle = ("test.srt", b"00:00:00,000 --> 00:00:01,000\nTest")
            args = ("history", Settings(), None, subtitle)
            first, second = "a" * 32, "b" * 32
            with patch("omnivoice.cli.studio.threading.Thread"):
                studio.submit(*args, job_id=first)
                with self.assertRaises(InputError):
                    studio.submit(*args, job_id=second)
                # Simulate failure after rendering, when metadata is written.
                with (
                    patch.object(Path, "write_text", side_effect=OSError),
                    self.assertLogs("omnivoice.cli.studio", level="ERROR"),
                ):
                    studio._run(*args)
                self.assertEqual(studio.entries("history"), [])
                studio.submit(*args, job_id=second)
                studio._run(*args)
            model.generate.assert_called_once()
            self.assertIn("error", studio.status(first))
            self.assertEqual(
                studio.status(second)["id"], studio.entries("history")[0]["id"]
            )
            self.assertEqual(studio.status("c" * 32), {})
            self.assertFalse(any((Path(temp) / ".subtitle-work").iterdir()))

    def test_markup_and_long_unclosed_tags(self):
        # Preserve literal, unclosed text and decode entities only after
        # stripping WebVTT and ASS markup.
        timing = b"00:00:00,000 --> 00:00:01,000\n"
        body = rb"<v Bob>{\i1}A &amp; B</v> <open"
        self.assertEqual(parse_subtitles(timing + body)[0].text, "A & B <open")
        for marker in (b"<", b"{\\"):
            with self.assertRaises(InputError):
                parse_subtitles(timing + marker * 128000)

    def test_srt_and_invalid_blocks(self):
        valid = "1\r\n00:00:01,210 --> 00:00:02,005\r\n你好"
        self.assertEqual(parse_subtitles(valid.encode("gbk"))[0].text, "你好")
        # Malformed entries must never be silently skipped or spoken as text.
        for invalid in (
            "",
            valid.replace("02,005", "01,000"),
            valid + "\n" + valid,
            valid + "\n\n2\nbad time\n文本",
        ):
            with self.subTest(source=invalid), self.assertRaises(InputError):
                parse_subtitles(invalid.encode())


class ListenerTest(unittest.TestCase):
    def test_busy_port_before_model_load(self):
        # Hold the real port through startup so a failed bind cannot fall
        # through to model loading or silently select another port.
        with (
            socket.create_server(("127.0.0.1", 0)) as occupied,
            patch.object(demo.OmniVoice, "from_pretrained") as load,
            self.assertLogs(level="ERROR") as logs,
        ):
            port = str(occupied.getsockname()[1])
            self.assertEqual(demo.main(["--port", port]), 1)
            self.assertIn(f"127.0.0.1:{port}", logs.output[-1])
            load.assert_not_called()

    def _launch(self, root, *options):
        # Load the real Uvicorn middleware stack without starting a tunnel,
        # downloading weights or touching the owner's studio directory.
        with (
            patch.dict(os.environ, {"FORWARDED_ALLOW_IPS": "*"}),
            patch.object(demo.logging, "basicConfig"),
            patch.object(
                demo.OmniVoice,
                "from_pretrained",
                return_value=SimpleNamespace(sampling_rate=24000),
            ),
            patch.object(
                demo,
                "build_studio",
                side_effect=lambda *a, **kw: build_studio(*a, root=root, **kw),
            ),
            patch.object(demo.networking, "setup_tunnel") as tunnel,
            patch.object(demo.uvicorn, "Server") as server,
        ):
            self.assertEqual(demo.main(["--device", "cpu", "--port", "0", *options]), 0)
            self.assertEqual(tunnel.called, "--share" in options)
            config = server.call_args.args[0]
            config.load()
            return config.loaded_app

    def test_forwarding_policy(self):
        # Direct and shared listeners use the transport peer. Only the
        # designated proxy may supply a browser address and HTTPS scheme.
        for options, peer, forwarded, secure in (
            (("--ip", "localhost", "--also-local"), "127.0.0.1", False, False),
            (("--share",), "127.0.0.1", False, True),
            (("--trusted-proxy", "192.0.2.1"), "127.0.0.1", False, False),
            (("--trusted-proxy", "192.0.2.1"), "192.0.2.1", True, True),
        ):
            with (
                self.subTest(options=options, peer=peer),
                tempfile.TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                client = TestClient(
                    self._launch(root, *options),
                    client=(peer, 1234),
                    headers={"X-OmniVoice": "studio", "X-Forwarded-Proto": "https"},
                )
                secret = secrets.token_urlsafe(20)
                login = dict(username="owner", secret=secret)
                setup = dict(
                    login,
                    confirm=secret,
                    code=(root / "setup-code.txt").read_text().strip(),
                )
                response = client.post("/setup", data=setup)
                self.assertEqual("Secure" in response.headers["set-cookie"], secure)
                # Distinct forwarded clients get independent budgets only
                # when their identity comes from the configured peer.
                with patch(
                    "omnivoice.cli.studio_web.Account.verify", return_value=False
                ):
                    for index in range(9):
                        response = client.post(
                            "/login",
                            data=login,
                            headers={"X-Forwarded-For": f"192.0.2.{index + 10}"},
                        )
                        expected = 401 if forwarded or index < 8 else 429
                        self.assertEqual(response.status_code, expected)


class AccessTest(unittest.TestCase):
    def test_stream_limit(self):
        # Deliver a multipart body in multiple ASGI events. The over-budget
        # chunk must be rejected before the parser consumes it or calls setup.
        with tempfile.TemporaryDirectory() as temp:
            app = build_studio(SimpleNamespace(sampling_rate=24000), [], {}, Path(temp))
            headers = [
                (b"x-omnivoice", b"studio"),
                (b"content-type", b"multipart/form-data; boundary=test"),
            ]
            scope = dict(
                type="http",
                method="POST",
                path="/setup",
                query_string=b"",
                headers=headers,
                http_version="1.1",
                asgi={"spec_version": "2.4"},
            )
            prefix = b'--test\r\nContent-Disposition: form-data; name="part"; filename="test"\r\n\r\n'

            async def send(event):
                if event["type"] == "http.response.start":
                    statuses.append(event["status"])

            async def receive():
                if not chunks:
                    return {"type": "http.disconnect"}
                chunk = chunks.pop(0)
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": bool(chunks),
                }

            # Check missing and inaccurate lengths independently of transport.
            for extra in ([], [(b"content-length", b"1")]):
                statuses = []
                chunks = [prefix + b"a" * 9000, b"b" * 9000, b"\r\n--test--\r\n"]
                asyncio.run(app(dict(scope, headers=headers + extra), receive, send))
                self.assertEqual(statuses, [413])
                self.assertFalse((Path(temp) / "account.json").exists())

    def test_peer_throttling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = build_studio(SimpleNamespace(sampling_rate=24000), [], {}, root)
            headers = {"X-OmniVoice": "studio"}
            owner = TestClient(
                app,
                base_url="https://localhost",
                headers=headers,
                client=("127.0.0.1", 1234),
            )
            other = TestClient(app, headers=headers, client=("192.0.2.10", 1234))
            secret = secrets.token_urlsafe(20)
            login = dict(username="owner", secret=secret)
            setup = dict(
                login,
                confirm=secret,
                code=(root / "setup-code.txt").read_text().strip(),
            )
            response = owner.post("/setup", data=setup)
            self.assertIn("Secure", response.headers["set-cookie"])
            owner.post("/logout")
            # An unrelated peer exhausting its own budget must not lock out
            # the legitimate owner. Avoid repeated password hashing here.
            with patch("omnivoice.cli.studio_web.Account.verify", return_value=False):
                for _ in range(8):
                    self.assertEqual(other.post("/login", data=login).status_code, 401)
                self.assertEqual(other.post("/login", data=login).status_code, 429)
            self.assertEqual(owner.post("/login", data=login).status_code, 200)

    def test_remote_setup_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = SimpleNamespace(sampling_rate=24000)
            # An old generated password cannot open or initialize the studio.
            legacy = secrets.token_urlsafe(20)
            (root / "password.txt").write_text(legacy, encoding="utf-8")
            headers = {"X-OmniVoice": "studio"}
            client = TestClient(
                build_studio(model, [], {}, root),
                base_url="http://localhost",
                client=("192.0.2.15", 1234),
                headers=headers,
            )
            state = client.get("/login").json()
            self.assertTrue(state["setup"] and state["needsCode"])
            old = {"username": "admin", "secret": legacy}
            self.assertEqual(client.post("/login", data=old).status_code, 409)
            secret = secrets.token_urlsafe(20)
            login = {"username": "配音师", "secret": secret}
            setup = dict(login, confirm=secret)
            self.assertEqual(client.post("/setup", data=setup).status_code, 403)
            code = root / "setup-code.txt"
            setup["code"] = code.read_text().strip()
            self.assertEqual(client.post("/setup", data=setup).status_code, 200)
            self.assertFalse(code.exists())
            self.assertNotIn(secret, (root / "account.json").read_text())
            self.assertEqual(client.get("/library").status_code, 200)

            # A stale setup tab cannot replace the owner, even after restart.
            restarted = TestClient(build_studio(model, [], {}, root), headers=headers)
            self.assertFalse(restarted.get("/login").json()["setup"])
            self.assertEqual(restarted.post("/setup", data=setup).status_code, 409)
            self.assertEqual(restarted.post("/login", data=old).status_code, 401)
            self.assertEqual(restarted.post("/login", data=login).status_code, 200)

    def test_private_media_and_session_revocation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = TestClient(
                build_studio(SimpleNamespace(sampling_rate=24000), [], {}, root),
                base_url="http://127.0.0.1",
                client=("127.0.0.1", 1234),
            )
            key = "a" * 32
            folder = root / "history" / key
            folder.mkdir()
            (folder / "info.json").write_text('{"created": 1}', encoding="utf-8")
            (folder / "audio.wav").write_bytes(b"test-recording")
            link = f"/media/history/{key}"
            headers = {"X-OmniVoice": "studio"}
            for url in (link, link + "?download=true", "/library", "/job"):
                self.assertEqual(client.get(url).status_code, 401)
            for route in ("/generate", "/preview", "/voices", "/extract"):
                self.assertEqual(client.post(route, headers=headers).status_code, 401)

            # Both the browser-origin guard and a valid login are necessary.
            login = {"username": "owner", "secret": secrets.token_urlsafe(20)}
            # Loopback peers include reverse proxies, so even localhost needs
            # the single-use code before the first owner can be created.
            self.assertTrue(client.get("/login").json()["needsCode"])
            setup = dict(login, confirm=login["secret"])
            self.assertEqual(
                client.post("/setup", data=setup, headers=headers).status_code, 403
            )
            setup["code"] = (root / "setup-code.txt").read_text().strip()
            setup["confirm"] = "mismatch"
            self.assertEqual(
                client.post("/setup", data=setup, headers=headers).status_code, 400
            )
            setup["confirm"] = login["secret"]
            self.assertEqual(client.post("/setup", data=setup).status_code, 403)
            self.assertEqual(
                client.post("/setup", data=setup, headers=headers).status_code, 200
            )
            self.assertEqual(client.post("/logout", headers=headers).status_code, 200)
            self.assertEqual(client.post("/login", data=login).status_code, 403)
            self.assertEqual(
                client.post("/login", data=login, headers=headers).status_code, 200
            )
            token = client.cookies[COOKIE]
            partial = client.get(link, headers={"Range": "bytes=0-3"})
            self.assertEqual((partial.status_code, partial.content), (206, b"test"))
            self.assertEqual(client.get("/password.txt").status_code, 404)
            self.assertEqual(client.delete(link).status_code, 403)
            self.assertEqual(client.post("/logout", headers=headers).status_code, 200)
            self.assertEqual(
                client.get(link, headers={"Cookie": f"{COOKIE}={token}"}).status_code,
                401,
            )
            client.post("/login", data=login, headers=headers)
            self.assertEqual(client.delete(link, headers=headers).status_code, 200)
            self.assertFalse(folder.exists())
