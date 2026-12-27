"""Online demo: the same detector as app.py, hosted on Streamlit Community Cloud.

To try it on this computer:  streamlit run online/streamlit_app.py
"""

import os
import sys
from pathlib import Path
from threading import Lock

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# Streamlit only looks for modules next to this file, so add the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.page import CSS, INTRO, LIMITS, load_detector, load_examples, render  # noqa: E402

PRIVACY = """The texts are processed on Streamlit's servers, and this app does not save them.
Please do not paste anything private."""
MAX_CHARACTERS = 20_000  # keeps the app responsive for other visitors


@st.cache_resource(show_spinner="Loading the models. The first start takes a few minutes...")
def shared_detector():
    """Load the models once for all visitors, with a lock to serve one at a time."""
    return load_detector(), Lock()


def fill(example):
    """Put an example into the two text boxes."""
    st.session_state.document = example["document"]
    st.session_state.answer = example["answer"]


st.set_page_config(page_title="Hallucination detector", page_icon="🔎", layout="wide")
st.markdown(INTRO)
st.caption(PRIVACY)
detector, lock = shared_detector()

left, right = st.columns(2)
left.text_area("Source document", key="document", height=300, max_chars=MAX_CHARACTERS)
right.text_area("Answer to check", key="answer", height=300, max_chars=MAX_CHARACTERS)

st.caption("Real examples from the RAGTruth test set")
examples = load_examples()
for column, example in zip(st.columns(len(examples)), examples):
    column.button(example["label"], on_click=fill, args=(example,), width="stretch")

if st.button("Check the answer", type="primary", width="stretch"):
    answer = st.session_state.answer
    try:
        with st.spinner("Checking each sentence..."), lock:
            result = detector.analyse(st.session_state.document, answer)
        st.html(f"<style>{CSS}</style>{render(answer, *result)}")
    except ValueError as error:
        st.error(str(error))

st.markdown(LIMITS)
