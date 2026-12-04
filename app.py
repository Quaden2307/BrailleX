"""Streamlit demo.

Upload a photo (or paste braille), pick reader + translator from dropdowns, show braille, LaTeX
source, and rendered math (st.latex). Also show the charts from results/ (never the demo_ ones).
"""
import os
import re
import tempfile
from pathlib import Path

import streamlit as st

import braille
import models

RESULTS = Path(__file__).parent / "results"

load_reader = st.cache_resource(models.get_reader)
load_translator = st.cache_resource(models.get_translator)


@st.cache_data(show_spinner="Reading the page...")
def read_photo(reader_name: str, suffix: str, photo: bytes) -> str:
    """Cached, so switching the translator does not read the same photo again."""
    # Readers take a path, so the upload goes through a temp file.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
        file.write(photo)
    try:
        return load_reader(reader_name).read(file.name)
    finally:
        os.unlink(file.name)


def show(braille_text: str, translator_name: str):
    """The braille, then its LaTeX source and the rendered math."""
    st.caption("Braille")
    st.code(braille_text, language=None)
    try:
        latex = load_translator(translator_name).translate(braille_text)
    except models.NOT_READY as error:
        st.warning(f"Translator {translator_name!r} is not ready yet: {error}")
        return
    st.caption("LaTeX")
    st.code(latex, language="latex")
    for line in latex.splitlines():
        if line.strip():
            # Math mode drops spaces ("3 4" would render as 34), so a space the student left is
            # drawn as "\ ". The space that only ends a command such as "\times " stays as it is.
            st.latex(re.sub(r"(\\[A-Za-z]+ )| ", lambda match: match.group(1) or r"\ ", line.strip()))


st.title("BrailleX")
st.caption("Braille math photo to LaTeX. A reading aid for the teacher, not an auto-grader.")
reader_name = st.sidebar.selectbox("Reader (photo to braille)", list(models.READERS))
translator_name = st.sidebar.selectbox("Translator (braille to LaTeX)", list(models.TRANSLATORS))

photo_tab, text_tab = st.tabs(["Photo", "Braille text"])

with photo_tab:
    upload = st.file_uploader("Photo of a braille page", type=["png", "jpg", "jpeg"])
    if upload:
        st.image(upload)
        try:
            page = read_photo(reader_name, Path(upload.name).suffix, upload.getvalue())
        except models.NOT_READY as error:
            st.warning(f"Reader {reader_name!r} is not ready yet: {error}")
        else:
            show(page, translator_name)

with text_tab:
    pasted = st.text_area("Paste Unicode braille", value=braille.cells("3456 1 5 235 3456 12"))  # 1+2
    if pasted.strip():
        show(pasted.strip(), translator_name)

st.divider()
st.subheader("Results")
charts = [path for path in sorted(RESULTS.glob("*.png")) if not path.name.startswith("demo_")]
for chart in charts:
    st.image(str(chart))
if not charts:
    st.caption("No charts yet. Run evaluate.py on the test sets, then plots.py.")
