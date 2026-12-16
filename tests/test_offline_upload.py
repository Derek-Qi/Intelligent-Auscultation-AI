"""Offline workbench tests: only synthetic, in-memory audio."""

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
from streamlit.testing.v1 import AppTest

from research.demo_case import generate_fixture
from respiratory.features import TARGET_SR
from webui.audio import audio_bytes, decode_wav

ROOT = Path(__file__).resolve().parents[1]


def encode(samples, rate=TARGET_SR, fmt="WAV", subtype="FLOAT"):
    buffer = BytesIO()
    sf.write(buffer, samples, rate, format=fmt, subtype=subtype)
    return buffer.getvalue()


class DecoderTests(unittest.TestCase):
    def test_inclusive_duration_and_channel_boundaries(self):
        for n in (TARGET_SR // 5, 120 * TARGET_SR):
            audio, rate, channels = decode_wav(BytesIO(encode(np.zeros(n))))
            self.assertEqual((len(audio), rate, channels), (n, TARGET_SR, 1))
        stereo = np.tile([2., -1.], (TARGET_SR, 1))
        mono, _, channels = decode_wav(BytesIO(encode(stereo)))
        self.assertEqual(channels, 2)
        np.testing.assert_allclose(mono, .25)
        for rate in (1_000, 192_000):
            _, actual, channels = decode_wav(BytesIO(encode(np.zeros((rate // 5, 8)), rate)))
            self.assertEqual((actual, channels), (rate, 8))

    def test_invalid_wav_metadata_format_and_samples(self):
        cases = [
            (encode(np.zeros(TARGET_SR // 5 - 1)), "音频时长"),
            (encode(np.zeros(120 * TARGET_SR + 1)), "音频时长"),
            (encode(np.zeros((TARGET_SR, 9))), "声道"),
            (encode(np.zeros(1), 1), "采样率"),
            (encode(np.zeros(192_001), 192_001), "采样率"),
            (encode(np.zeros(TARGET_SR), fmt="FLAC", subtype="PCM_16"), "WAV"),
        ]
        for value in (np.nan, np.inf, -np.inf):
            cases.append((encode(np.full(TARGET_SR, value)), "采样值"))
        for payload, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                decode_wav(BytesIO(payload))


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("webui.audio.demo_cycles", return_value=pd.DataFrame()))
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=75).run()
        self.app.radio(key="source_mode").set_value("本地 WAV").run()
        self.assert_no_selection()
        self.assertFalse(self.app.error)

    def assert_no_selection(self):
        self.assertFalse(self.app.exception)
        self.assertIsNone(self.app.session_state["selection"])
        self.assertNotIn("predictions", self.app.session_state)

    def upload(self, payload):
        self.app.file_uploader[0].set_value(("demo.wav", payload, "audio/wav")).run()
        self.assertFalse(self.app.exception)

    def test_replacement_and_clear_discard_old_outputs_and_allow_recovery(self):
        tone = audio_bytes(generate_fixture("tone"), TARGET_SR)
        for payload, reason in ((b"", "文件为空"), (b"not audio", "文件损坏"),
                                (encode(np.full(TARGET_SR, np.nan)), "采样值")):
            with self.subTest(reason=reason):
                self.upload(tone)
                self.assertFalse(self.app.error)
                self.assertIsNotNone(self.app.session_state["selection"])
                self.app.session_state["predictions"] = {"stale": True}
                self.upload(payload)
                self.assert_no_selection()
                self.assertNotIn("local_wav", self.app.session_state)
                self.assertIn(reason, self.app.error[0].value)
                self.assertNotIn("BytesIO", self.app.error[0].value)
        self.upload(tone)
        self.assertFalse(self.app.error)
        self.app.session_state["predictions"] = {"stale": True}
        self.app.file_uploader[0].clear().run()
        self.assert_no_selection()
        self.assertNotIn("local_wav", self.app.session_state)
        self.assertFalse(self.app.error)

    def test_silence_and_empty_interval_warn_instead_of_classifying(self):
        self.upload(encode(np.zeros(TARGET_SR)))
        self.assert_no_selection()
        self.assertIn("幅值没有变化", self.app.warning[0].value)
        self.upload(audio_bytes(generate_fixture("tone"), TARGET_SR))
        self.app.slider[0].set_value((1., 1.)).run()
        self.assert_no_selection()
        self.assertIn("至少", self.app.warning[0].value)
