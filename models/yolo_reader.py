"""YOLO nano BrailleReader (photo -> Unicode braille). TODO(mark)

Load weights/best.pt, detect cells (class = which of the 64 dot patterns), then group boxes into
rows, sort left to right, turn wide gaps into blank cells (U+2800, not ASCII spaces), and return
one text line per page row joined with newlines.
"""


class YoloReader:
    def read(self, image_path: str) -> str:
        raise NotImplementedError("TODO(mark)")
