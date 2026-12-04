"""The two contracts every model must follow. See AGENTS.md."""
from typing import Protocol


class BrailleReader(Protocol):
    """Stage 1: photo -> Unicode braille text.

    One text line per page line, joined with "\\n". Blank cells are U+2800, not ASCII spaces.
    """

    def read(self, image_path: str) -> str: ...


class Translator(Protocol):
    """Stage 2: Unicode braille text -> LaTeX math, with no $ around it.

    A cell the model cannot read becomes "?". Never guess, never fix the student's math.
    """

    def translate(self, braille: str) -> str: ...
