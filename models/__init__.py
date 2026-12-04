"""Model registry: name -> factory. Add a line here to make a model usable everywhere.

Each factory imports its model inside the function, so the eval and the app run with the lookup
baseline even when torch and ultralytics are not installed.
"""
from models.base import BrailleReader, Translator


def _lookup():
    from models.lookup_translator import LookupTranslator
    return LookupTranslator()


def _transformer():
    from models.transformer_translator import TransformerTranslator  # TODO(mark)
    return TransformerTranslator()


def _yolo():
    from models.yolo_reader import YoloReader  # TODO(mark)
    return YoloReader()


TRANSLATORS = {"lookup": _lookup, "transformer": _transformer}
READERS = {"yolo": _yolo}
# What a model raises while its code, weights or libraries are not there yet. evaluate.py and the
# app report these as "not ready" instead of crashing.
NOT_READY = (NotImplementedError, FileNotFoundError, ModuleNotFoundError)


def _get(registry: dict, kind: str, name: str):
    if name not in registry:
        raise ValueError(f"unknown {kind} {name!r}. Choose from: {', '.join(registry)}")
    return registry[name]()


def get_translator(name: str) -> Translator:
    return _get(TRANSLATORS, "translator", name)


def get_reader(name: str) -> BrailleReader:
    return _get(READERS, "reader", name)
