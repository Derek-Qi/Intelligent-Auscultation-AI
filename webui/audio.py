"""WAV input, segment selection and acoustic visualizations."""

from io import BytesIO
import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from respiratory.features import HOP_LENGTH, MEL_CENTERS_HZ, TARGET_SR, logmel_db, prepare_audio, resample_audio
from respiratory.quality import MIN_SEGMENT_SECONDS, model_interval
from research.demo_case import generate_fixture
from webui.shared import DATA_DIR, LABELS, Selection, demo_cycles, label_name, set_selection


MIN_SEGMENT_S = MIN_SEGMENT_SECONDS
MAX_AUDIO_S = 120
MAX_CHANNELS = 8
MIN_RATE_HZ = 1_000
MAX_RATE_HZ = 192_000


def decode_wav(source: Path | BytesIO) -> tuple[np.ndarray, int, int]:
    with sf.SoundFile(source) as wav:
        if wav.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError("请选择实际编码为 WAV 的文件。")
        if not MIN_RATE_HZ <= wav.samplerate <= MAX_RATE_HZ:
            raise ValueError(f"采样率需为 {MIN_RATE_HZ:,}–{MAX_RATE_HZ:,} Hz。")
        if not 1 <= wav.channels <= MAX_CHANNELS:
            raise ValueError(f"文件需要 1–{MAX_CHANNELS} 个声道。")
        if not (MIN_SEGMENT_S <= wav.frames / wav.samplerate <= MAX_AUDIO_S):
            raise ValueError(f"音频时长需为 {MIN_SEGMENT_S:g}–{MAX_AUDIO_S} 秒。")
        channels = wav.read(dtype="float32", always_2d=True)
        if len(channels) != wav.frames:
            raise ValueError("无法完整读取 WAV 音频。")
        if not np.isfinite(channels).all():
            raise ValueError("音频包含无效的采样值。")
        peak = float(np.max(np.abs(channels)))
        if peak > 1.0:
            channels /= peak
        return channels.mean(axis=1), wav.samplerate, wav.channels


@st.cache_data(show_spinner=False, max_entries=8)
def _load_demo(path: Path, modified_ns: int) -> tuple[np.ndarray, int, int]:
    return decode_wav(path)


def _handle_upload(widget_key: str) -> None:
    st.session_state.pop("local_wav", None)
    st.session_state.pop("local_wav_error", None)
    upload = st.session_state.get(widget_key)
    if upload is None:
        return
    try:
        name = Path(upload.name.replace("\\", "/")).name
        payload = upload.getvalue()
        if not payload:
            raise ValueError("文件为空，请选择含音频的 WAV 文件。")
        audio = decode_wav(BytesIO(payload))
        st.session_state["local_wav"] = (name, upload.file_id, audio)
    except ValueError as exc:
        st.session_state["local_wav_error"] = str(exc)
    except (OSError, RuntimeError):
        st.session_state["local_wav_error"] = "文件损坏或编码不受支持，请重新选择 WAV 文件。"


def _remove_upload() -> None:
    st.session_state.pop("local_wav", None)
    st.session_state.pop("local_wav_error", None)
    st.session_state["upload_slot"] = st.session_state.get("upload_slot", 0) + 1


def _remember_choice(widget_key: str) -> None:
    st.session_state[f"stored_{widget_key}"] = st.session_state[widget_key]


def _select_item(label: str, options: list, key: str, **kwargs):
    saved = st.session_state.get(f"stored_{key}")
    index = options.index(saved) if saved in options else 0
    return st.selectbox(
        label, options, key=key, index=index, on_change=_remember_choice, args=(key,), **kwargs
    )


def audio_bytes(samples: np.ndarray, sr: int) -> bytes:
    buffer = BytesIO()
    peak = max(1.0, float(np.max(np.abs(samples))))
    sf.write(buffer, samples / peak, sr, subtype="PCM_16", format="WAV")
    return buffer.getvalue()


def _gain_range(samples: np.ndarray, rate: int) -> pd.DataFrame:
    """Show an envelope to retain impulses when plotting long recordings."""
    width = math.ceil(len(samples) / 1200)
    starts = np.arange(0, len(samples), width)
    return pd.DataFrame(
        {
            "s": (starts + np.minimum(width, len(samples) - starts) / 2) / rate,
            "lo": np.minimum.reduceat(samples, starts),
            "hi": np.maximum.reduceat(samples, starts),
        }
    )


def waveform(samples: np.ndarray, rate: int, start: float, end: float, used=None) -> alt.Chart:
    duration = len(samples) / rate
    x_scale = alt.Scale(domain=[0, duration])
    band = (
        alt.Chart(pd.DataFrame({"start": [start], "end": [end]}))
        .mark_rect(color="#0A6574", opacity=0.16)
        .encode(x=alt.X("start:Q", scale=x_scale, title="录音时间 (s)"), x2="end:Q")
    )
    data = _gain_range(samples, rate)
    peaks = (
        alt.Chart(data)
        .mark_area(color="#2366A3", opacity=0.85)
        .encode(
            x=alt.X("s:Q", scale=x_scale, title="录音时间 (s)"),
            y=alt.Y("lo:Q", title="幅值"),
            y2="hi:Q",
            tooltip=[
                alt.Tooltip("s:Q", title="录音时间 (s)", format=".3f"),
                alt.Tooltip("lo:Q", title="最低幅值", format=".5f"),
                alt.Tooltip("hi:Q", title="最高幅值", format=".5f"),
            ],
        )
    )
    chart = band + peaks
    if used is not None:
        limits = alt.Chart(pd.DataFrame({"s": list(used)})).mark_rule(
            color="#923E25", strokeDash=[5, 3], size=2
        ).encode(x=alt.X("s:Q", scale=x_scale, title="录音时间 (s)"))
        chart += limits
    return chart.properties(height=220)


def spectrogram(samples: np.ndarray, rate: int, start: float, color_range=None) -> alt.Chart:
    features = logmel_db(resample_audio(samples, rate))
    bands, frames = features.shape
    step = max(1, math.ceil(frames * bands / 4400))
    starts = np.arange(0, frames, step)
    ends = np.minimum(starts + step, frames)
    # Aggregate neighboring dB values in linear power before display.
    power = np.power(10, (features - features.max()) / 10)
    bins = np.add.reduceat(power, starts, axis=1) / (ends - starts)
    values = 10 * np.log10(np.maximum(bins, 1e-12)) + features.max()
    lo = start + np.maximum(0, starts - 0.5) * HOP_LENGTH / TARGET_SR
    hi = np.minimum(
        start + (ends - 0.5) * HOP_LENGTH / TARGET_SR, start + len(samples) / rate
    )
    valid = hi > lo
    lo, hi, values = lo[valid], hi[valid], values[:, valid]
    frequency_bins = np.arange(1, bands + 1)
    peak = float(values.max())
    cells = pd.DataFrame(
        {
            "start": np.tile(lo, bands),
            "end": np.tile(hi, bands),
            "band": np.repeat(frequency_bins, len(lo)),
            "upper": np.repeat(frequency_bins + 1, len(lo)),
            "center": np.repeat(MEL_CENTERS_HZ, len(lo)),
            "db": values.ravel(),
        }
    )
    return (
        alt.Chart(cells)
        .mark_rect()
        .encode(
            x=alt.X("start:Q", title="录音时间 (s)", scale=alt.Scale(zero=False, nice=False)),
            x2="end:Q",
            y=alt.Y("band:Q", title="Mel 频带", scale=alt.Scale(zero=False)),
            y2="upper:Q",
            color=alt.Color(
                "db:Q", title="Mel 能量 (dB)", scale=alt.Scale(scheme="viridis", domain=color_range if color_range is not None else [peak - 65, peak], clamp=True)
            ),
            tooltip=[
                alt.Tooltip("start:Q", title="录音时间 (s)", format=".3f"),
                alt.Tooltip("band:Q", title="Mel 频带"),
                alt.Tooltip("center:Q", title="中心频率 (Hz)", format=".0f"),
                alt.Tooltip("db:Q", title="Mel 能量 (dB)", format=".1f"),
            ],
        )
        .properties(height=220)
    )


def _demo_controls(cycles: pd.DataFrame) -> tuple[Path, pd.Series]:
    labels = [key for key in LABELS if key in set(cycles["label"])]
    category = _select_item("示例标注类别", labels, "demo_category", format_func=label_name)
    examples = cycles.loc[cycles["label"] == category]
    recording = _select_item(
        "官方测试录音", sorted(examples["recording"].unique()), f"demo_recording_{category}"
    )
    options = examples.loc[examples["recording"] == recording].sort_values("start_s")
    by_id = options.set_index("cycle_id", drop=False)

    def describe(cycle_id: str) -> str:
        row = by_id.loc[cycle_id]
        return f"{row.start_s:.3f}–{row.end_s:.3f} 秒"

    chosen = _select_item(
        "标注呼吸周期", options["cycle_id"].tolist(), f"cycle_{category}_{recording}", format_func=describe
    )
    return DATA_DIR / f"{recording}.wav", by_id.loc[chosen]


def _select_bounds(duration: float, annotation: pd.Series | None, key: str) -> tuple[float, float, bool]:
    use_annotation = False
    if annotation is not None:
        annotation_key = f"annotation_{key}"
        use_annotation = st.checkbox(
            "采用示例的人工标注边界",
            value=st.session_state.get(f"stored_{annotation_key}", True),
            key=annotation_key,
            on_change=_remember_choice,
            args=(annotation_key,),
        )
    if use_annotation:
        return float(annotation.start_s), float(annotation.end_s), True
    start = 0.0
    end = min(4.0, duration)
    if annotation is not None:
        start = float(annotation.start_s)
        end = min(float(annotation.end_s), duration)
    segment_key = f"segment_{key}"
    start, end = st.slider(
        "手动截取区间 (秒)",
        min_value=0.0,
        max_value=duration,
        value=st.session_state.get(f"stored_{segment_key}", (start, end)),
        step=0.01,
        format="%.2f",
        key=segment_key,
        on_change=_remember_choice,
        args=(segment_key,),
        help="拖动两端选择一段呼吸周期。模型的时间窗设置会在报告中列出。",
    )
    return start, end, False


def show(next_page) -> None:
    st.title("音频工作台")
    st.caption("上传 WAV、选择 ICBHI 录音或用合成测试音体验双模型识别。")
    cycles = demo_cycles()
    source_col, segment_col = st.columns(2, gap="large")
    annotation = None
    file_error = None
    audio = None

    with source_col:
        with st.container(border=True):
            st.subheader("音频来源")
            options = ["合成测试音", "本地 WAV", "官方测试示例"]
            default_source = "合成测试音" if cycles.empty else "官方测试示例"
            saved_mode = st.session_state.get("stored_source_mode", default_source)
            mode = st.radio(
                "来源", options, index=options.index(saved_mode), horizontal=True, key="source_mode",
                on_change=_remember_choice, args=("source_mode",),
            )
            try:
                if mode == "官方测试示例":
                    if cycles.empty:
                        st.info("安装官方数据并生成周期清单后可选择示例。你也可以直接上传 WAV。")
                    else:
                        path, annotation = _demo_controls(cycles)
                        if not path.is_file():
                            raise ValueError("当前示例录音缺失。请检查 ICBHI_DATA_DIR。")
                        audio = _load_demo(path, path.stat().st_mtime_ns)
                        name = path.name
                        identity = str(annotation.cycle_id)
                elif mode == "合成测试音":
                    audio = (generate_fixture("tone"), TARGET_SR, 1)
                    name, identity = "193 Hz 合成测试音", "synthetic-tone-193-v1"
                    st.caption("用合成信号检查播放、选段、识别和导出。该信号没有呼吸音标注。")
                else:
                    widget_key = f"local_upload_{st.session_state.get('upload_slot', 0)}"
                    current_file = st.file_uploader(
                        "选择 WAV 文件", type=["wav"], key=widget_key,
                        on_change=_handle_upload, args=(widget_key,),
                    )
                    st.caption(
                        f"最多 32 MB，{MIN_SEGMENT_S:g}–{MAX_AUDIO_S} 秒，"
                        f"{MIN_RATE_HZ:,}–{MAX_RATE_HZ:,} Hz，1–{MAX_CHANNELS} 声道。"
                        "上传内容留在本地运行会话中。"
                    )
                    file_error = st.session_state.get("local_wav_error")
                    snapshot = st.session_state.get("local_wav")
                    if snapshot is not None:
                        name, identity, audio = snapshot
                        if current_file is None:
                            st.text(name)
                            st.button("移除此录音", on_click=_remove_upload)
            except (OSError, RuntimeError, ValueError) as exc:
                file_error = str(exc)

    if audio is None:
        set_selection(None)
        if file_error:
            st.error(f"无法读取录音。{file_error}")
        return

    signal, rate, channels = audio
    duration = len(signal) / rate
    with segment_col:
        with st.container(border=True):
            st.subheader("呼吸周期")
            start, end, labeled = _select_bounds(duration, annotation, identity)
            lo = max(0, int(round(start * rate)))
            hi = min(len(signal), int(round(end * rate)))
            start, end = lo / rate, hi / rate
            chosen = signal[lo:hi]
            long_enough = len(chosen) / rate + 1e-6 >= MIN_SEGMENT_S
            has_signal = bool(len(chosen)) and np.ptp(chosen) > 0
            if long_enough and has_signal:
                st.write(f"已选 **{start:.3f}–{end:.3f} 秒** · 片段长 {(end - start):.3f} 秒")
                selection = Selection(
                    source=mode,
                    name=name,
                    sample_rate=rate,
                    channels=channels,
                    start_s=start,
                    end_s=end,
                    samples=chosen.copy(),
                    annotation=str(annotation.label) if labeled else None,
                    cycle_id=str(annotation.cycle_id) if labeled else None,
                )
                set_selection(selection)
                st.audio(audio_bytes(chosen, rate), format="audio/wav")
                st.page_link(next_page, label="前往 AI 识别", icon=":material/arrow_forward:")
            else:
                set_selection(None)
                if not long_enough:
                    st.warning(f"请选择至少 {MIN_SEGMENT_S:g} 秒的区间。")
                else:
                    st.warning("该区间的幅值没有变化。请选择包含呼吸声的区间。")
            if labeled:
                st.caption(f"人工标注 · {label_name(str(annotation.label))}")

    st.caption(
        f"全长 {duration:.3f} 秒 · {rate:,} Hz · {channels} 声道"
        " · 可视化和模型输入均使用声道平均后的音频"
    )
    used = model_interval(len(chosen), rate, start) if long_enough else (start, end)
    cropped = end - start - (used[1] - used[0]) > 1e-6
    waveform_col, spectral_col = st.columns(2, gap="large")
    with waveform_col:
        st.subheader("录音波形")
        st.altair_chart(waveform(signal, rate, start, end, used if cropped else None))
        st.caption("浅色范围标记所选区间。图线保留每个显示区间的最小与最大幅值。")
        with st.expander("播放完整录音"):
            st.audio(audio_bytes(signal, rate), format="audio/wav")
    with spectral_col:
        st.subheader("片段 Log-Mel 频谱")
        if long_enough:
            st.altair_chart(spectrogram(prepare_audio(chosen, rate), TARGET_SR, used[0]))
            st.caption(f"以 {TARGET_SR:,} Hz 重采样、沿 Mel 频带展示能量。横轴对应原录音时间。")
            if cropped:
                st.caption(f"虚线间为模型实际使用的 {used[0]:.3f}–{used[1]:.3f} 秒，频谱展示该区间。")
