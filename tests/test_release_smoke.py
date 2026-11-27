"""Exercise the first-run inference path without the ICBHI recordings."""

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from research.demo_case import generate_fixture
from respiratory import LABELS
from respiratory.features import TARGET_SR
from webui.audio import audio_bytes, decode_wav
from webui.shared import Selection

ROOT = Path(__file__).resolve().parents[1]


def classifier_page():
    import streamlit as st
    from webui.classification import show

    def empty_page():
        pass

    workbench = st.Page(empty_page, title="Workbench", url_path="workbench")
    report = st.Page(empty_page, title="Report", url_path="report")
    st.navigation([workbench, report], position="hidden")
    show(workbench, report)


def report_page():
    from webui.report import show

    show(None)


class FirstRunTests(unittest.TestCase):
    def classify(self, selection):
        app = AppTest.from_function(classifier_page, default_timeout=75)
        app.session_state["selection"] = selection
        app.run()
        self.assertFalse(app.exception)
        button = next(button for button in app.button if button.label == "运行双模型识别")
        app = button.click().run()
        self.assertFalse(app.exception)
        return app.session_state["predictions"]

    def test_example_runs_both_models_and_exposes_both_exports(self):
        with patch("webui.audio.demo_cycles", return_value=pd.DataFrame()):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=75).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="source_mode").value, "合成测试音")
            app.slider[0].set_value((0.0, 8.0)).run()
            self.assertFalse(app.exception)
        selection = app.session_state["selection"]
        meta = selection.metadata
        self.assertEqual((meta["start_s"], meta["end_s"]), (0.0, 8.0))
        self.assertEqual((meta["model_start_s"], meta["model_end_s"]), (1.0, 7.0))
        output = self.classify(selection)
        self.assertEqual(output["decision"]["state"], "classified")
        self.assertEqual(set(output["prediction"]), {"SVM", "CNN"})
        for result in output["prediction"].values():
            self.assertIn(result["label"], LABELS)
            self.assertEqual(set(result["scores"]), set(LABELS))
        report = AppTest.from_function(report_page, default_timeout=75)
        report.session_state["selection"] = selection
        report.session_state["predictions"] = output
        report.run()
        self.assertFalse(report.exception)
        self.assertEqual({button.proto.label for button in report.get("download_button")}, {"下载 JSON", "下载 Markdown"})

    def test_synthetic_quality_branches(self):
        for kind, state in (("white_noise", "review"), ("silence", "invalid")):
            with self.subTest(kind=kind):
                samples = generate_fixture(kind)
                selection = Selection("合成输入", kind, TARGET_SR, 1, 0, len(samples) / TARGET_SR, samples)
                output = self.classify(selection)
                self.assertEqual(output["decision"]["state"], state)
                self.assertIsNone(output["prediction"])

    def test_wav_decoder_accepts_pcm_and_rejects_invalid_input(self):
        tone = generate_fixture("tone")
        decoded, rate, channels = decode_wav(BytesIO(audio_bytes(tone, TARGET_SR)))
        self.assertEqual((rate, channels), (TARGET_SR, 1))
        np.testing.assert_allclose(decoded, tone, atol=1 / 32768, rtol=0)
        with self.assertRaisesRegex(ValueError, "音频时长"):
            decode_wav(BytesIO(audio_bytes(tone[:10], TARGET_SR)))
        with self.assertRaises(RuntimeError):
            decode_wav(BytesIO(b"not a WAV file"))
