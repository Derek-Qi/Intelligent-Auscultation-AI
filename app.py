"""Local Streamlit entry point for the ICBHI breathing-cycle project."""

import streamlit as st

from webui import audio, classification, report, research, review_lab
from webui.shared import USAGE_SCOPE


st.set_page_config(
    page_title="呼吸音实验室",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="auto",
)


def show_audio() -> None:
    audio.show(classify_page)


def show_classifier() -> None:
    classification.show(workbench_page, report_page)


def show_review() -> None:
    review_lab.show(classify_page)


def show_report() -> None:
    report.show(classify_page)


workbench_page = st.Page(show_audio, title="音频工作台", icon=":material/graphic_eq:", default=True)
classify_page = st.Page(
    show_classifier, title="AI 识别", icon=":material/model_training:", url_path="classify"
)
review_page = st.Page(show_review, title="复核实验", icon=":material/rule:", url_path="review")
research_page = st.Page(
    research.show, title="实验研究中心", icon=":material/monitoring:", url_path="research"
)
report_page = st.Page(show_report, title="分析报告", icon=":material/description:", url_path="report")
pages = [workbench_page, classify_page, review_page, research_page, report_page]
current_page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.header("呼吸音实验室")
    st.caption("ICBHI 2017 · 课程研究工具")
    st.space()
    for page in pages:
        st.page_link(page)
    st.divider()
    st.caption(USAGE_SCOPE)

current_page.run()
