"""Unified, lazily-initialised adapters for local OCR / HTR engines.

Every adapter implements the same runtime contract:

    runner = build_engine("tesseract")
    runner.is_available()          -> bool
    result = runner.recognize(pre) -> EngineResult(text, latency_ms)

Third-party imports happen *inside* ``_load`` so that importing this module
never fails on a machine that only has a subset of the engines installed, and
so that Track 1 can be unit tested without loading multi-hundred-megabyte
models.

Engines covered (plan: ">= 2 local OCR/HTR engines"):

* ``tesseract``  - classic LSTM OCR (``pytesseract`` + system binary)
* ``rapidocr``   - PaddleOCR DBNet + CRNN via ``rapidocr_onnxruntime``
* ``easyocr``    - CRAFT detector + CRNN recogniser
* ``paddleocr``  - PP-OCR (angle classifier + DB detector + CRNN)
* ``trocr``      - ``microsoft/trocr-small-handwritten`` (or ``trocr-base-handwritten``) HTR

No network calls are made except the one-off Hugging Face download performed by
``transformers`` when TrOCR weights are not cached.
"""

from __future__ import annotations

import importlib.util
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from .preprocess import PreprocessResult


class EngineUnavailableError(RuntimeError):
    """Raised when a requested OCR engine cannot be loaded on this machine."""


class EngineRunError(RuntimeError):
    """Raised when an engine is available but fails on a specific image."""


class EngineResult:
    """Text plus wall-clock inference latency for a single image."""

    __slots__ = ("text", "latency_ms", "engine")

    def __init__(self, text: str, latency_ms: float, engine: str) -> None:
        self.text = text
        self.latency_ms = float(latency_ms)
        self.engine = engine

    def __repr__(self) -> str:  # pragma: no cover - debugging aide
        return f"EngineResult(engine={self.engine!r}, latency_ms={self.latency_ms:.1f}, text={self.text[:40]!r})"


def _module_installed(module_name: str) -> bool:
    """Cheap availability probe that never imports the (heavy) module."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _normalise_whitespace(text: str) -> str:
    """Collapse engine-specific whitespace quirks into single spaces per line."""
    lines = [segment.strip() for segment in str(text).replace("\r", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


class BaseOCRRunner(ABC):
    """Common lifecycle, timing and error handling for all engines."""

    name: str = "base"
    line_level: bool = False

    def __init__(self) -> None:
        self._loaded = False

    # -- availability -----------------------------------------------------
    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True when the engine can be constructed on this machine."""

    def availability_reason(self) -> str:
        """Human-readable explanation shown by ``run_ocr --list-engines``."""
        return "available" if self.is_available() else "dependencies missing"

    # -- engine lifecycle -------------------------------------------------
    @abstractmethod
    def _load(self) -> None:
        """Import dependencies and construct the engine (called once)."""

    def load(self) -> None:
        if not self._loaded:
            self._load()
            self._loaded = True

    @abstractmethod
    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        """Run page-level recognition on a white-background BGR image."""

    def _recognize_lines(self, line_images: tuple[np.ndarray, ...]) -> str:
        """Default line-level behaviour: page-level fallback is an error."""
        raise NotImplementedError(
            f"{self.name} is a line-level engine without a page fallback"
        )

    # -- public API -------------------------------------------------------
    def recognize(
        self, preprocessed: PreprocessResult, condition: str = "preprocessed"
    ) -> EngineResult:
        """Recognise one image under ``raw``, ``prep_gray``, or ``prep_binary``."""
        self.load()
        started = time.perf_counter()
        try:
            if self.line_level:
                if condition == "prep_gray":
                    lines = preprocessed.gray_line_images or preprocessed.line_images
                    fallback = (
                        preprocessed.gray_image
                        if preprocessed.gray_image is not None
                        else preprocessed.image
                    )
                else:
                    lines = preprocessed.line_images
                    fallback = preprocessed.image
                if not lines:
                    lines = (fallback,)
                text = self._recognize_lines(lines)
            else:
                if condition == "prep_gray" and preprocessed.gray_image is not None:
                    page_bgr = preprocessed.gray_image
                else:
                    page_bgr = preprocessed.image
                text = self._recognize_page(page_bgr)
        except EngineRunError:
            raise
        except Exception as exc:  # engine-specific failures are normalised
            raise EngineRunError(f"{self.name} failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        return EngineResult(_normalise_whitespace(text), latency_ms, self.name)


# ---------------------------------------------------------------------------
# Tesseract
# ---------------------------------------------------------------------------


class TesseractRunner(BaseOCRRunner):
    """Page-level Tesseract LSTM OCR through ``pytesseract``."""

    name = "tesseract"
    line_level = False
    PSM = 6  # "assume a single uniform block of text"

    @staticmethod
    def _configure_cmd(pytesseract_module) -> None:
        import os
        import shutil

        override = os.environ.get("TESSERACT_CMD")
        if override:
            pytesseract_module.pytesseract.tesseract_cmd = override
        elif shutil.which("tesseract") is None and Path("/tmp/tess/bin/tesseract").is_file():
            pytesseract_module.pytesseract.tesseract_cmd = "/tmp/tess/bin/tesseract"

    @classmethod
    def is_available(cls) -> bool:
        if not _module_installed("pytesseract"):
            return False
        try:
            import pytesseract

            cls._configure_cmd(pytesseract)
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def availability_reason(self) -> str:
        if not _module_installed("pytesseract"):
            return "pytesseract not installed"
        try:
            import os
            import pytesseract

            self._configure_cmd(pytesseract)
            pytesseract.get_tesseract_version()
            override = os.environ.get("TESSERACT_CMD") or pytesseract.pytesseract.tesseract_cmd
            return f"available ({override})" if override != "tesseract" else "available"
        except Exception:
            return "pytesseract installed but the `tesseract` binary is not on PATH"

    def _load(self) -> None:
        import pytesseract  # validated in is_available

        self._configure_cmd(pytesseract)
        self._pytesseract = pytesseract

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        config = f"--oem 3 --psm {self.PSM} -c preserve_interword_spaces=1"
        return self._pytesseract.image_to_string(image_bgr, lang="eng", config=config)


# ---------------------------------------------------------------------------
# RapidOCR (PaddleOCR ONNX)
# ---------------------------------------------------------------------------


class RapidOCRRunner(BaseOCRRunner):
    """Page-level RapidOCR (PaddleOCR DBNet detector + CRNN recogniser via ONNX)."""

    name = "rapidocr"
    line_level = False

    @classmethod
    def is_available(cls) -> bool:
        return _module_installed("rapidocr_onnxruntime")

    def _load(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        result, _ = self._ocr(image_bgr)
        if not result:
            return ""
        # Sort boxes in natural reading order (top-to-bottom line bands, left-to-right).
        items: list[tuple[float, float, str]] = []
        for entry in result:
            try:
                box, text = entry[0], str(entry[1])
                ys = [float(pt[1]) for pt in box]
                xs = [float(pt[0]) for pt in box]
                items.append((min(ys), min(xs), text))
            except (IndexError, TypeError, ValueError):
                continue
        items.sort(key=lambda item: (round(item[0] / 12.0), item[1]))
        return "\n".join(text for _, _, text in items)


# ---------------------------------------------------------------------------
# EasyOCR
# ---------------------------------------------------------------------------


class EasyOCRRunner(BaseOCRRunner):
    """Page-level EasyOCR (CRAFT + CRNN) with greedy decoding."""

    name = "easyocr"
    line_level = False

    @classmethod
    def is_available(cls) -> bool:
        return _module_installed("easyocr") and _module_installed("torch")

    def _load(self) -> None:
        import easyocr

        # gpu=False keeps the run deterministic and portable; the corpus is small.
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        fragments = self._reader.readtext(rgb, detail=0, paragraph=True)
        return "\n".join(str(fragment) for fragment in fragments)


# ---------------------------------------------------------------------------
# PaddleOCR
# ---------------------------------------------------------------------------


class PaddleOCRRunner(BaseOCRRunner):
    """Page-level PaddleOCR PP-OCR pipeline."""

    name = "paddleocr"
    line_level = False

    @classmethod
    def is_available(cls) -> bool:
        return _module_installed("paddleocr") and _module_installed("torch") or (
            _module_installed("paddleocr") and _module_installed("paddle")
        )

    def _load(self) -> None:
        from paddleocr import PaddleOCR

        self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        result = self._ocr.ocr(image_bgr, cls=True)
        lines: list[str] = []
        for page in result or []:
            for entry in page or []:
                # entry = [box, (text, confidence)]
                try:
                    lines.append(str(entry[1][0]))
                except (IndexError, TypeError):
                    continue
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# TrOCR (handwritten)
# ---------------------------------------------------------------------------


class TrOCRRunner(BaseOCRRunner):
    """Line-level TrOCR handwriting transformer (``trocr-small-handwritten``)."""

    name = "trocr_handwritten"
    line_level = True
    MODEL_ID = "microsoft/trocr-small-handwritten"

    @classmethod
    def _has_local_weights(cls) -> bool:
        import os

        if os.environ.get("HF_HUB_OFFLINE") != "1" and os.environ.get("TRANSFORMERS_OFFLINE") != "1":
            return True
        slug = "models--" + cls.MODEL_ID.replace("/", "--")
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
        if not cache_dir.is_dir():
            return False
        for snap in cache_dir.iterdir():
            if any(snap.glob("*.safetensors")) or any(snap.glob("*.bin")):
                return True
        return False

    @classmethod
    def is_available(cls) -> bool:
        return (
            _module_installed("torch")
            and _module_installed("transformers")
            and _module_installed("sentencepiece")
            and cls._has_local_weights()
        )

    def availability_reason(self) -> str:
        if not (_module_installed("torch") and _module_installed("transformers")):
            return "torch/transformers missing"
        if not _module_installed("sentencepiece"):
            return "sentencepiece missing"
        if not self._has_local_weights():
            return f"offline mode and {self.MODEL_ID} weights not cached"
        return f"available ({self.MODEL_ID})"

    def _load(self) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._torch = torch
        self._processor = TrOCRProcessor.from_pretrained(self.MODEL_ID)
        self._model = VisionEncoderDecoderModel.from_pretrained(self.MODEL_ID)
        self._model.eval()

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        raise EngineRunError(
            "trocr_handwritten is line-level only; preprocessing must supply line crops"
        )

    def _recognize_lines(self, line_images: tuple[np.ndarray, ...]) -> str:
        if not line_images:
            return ""
        outputs: list[str] = []
        for line in line_images:
            if line.ndim == 2:
                rgb = cv2.cvtColor(line, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(line, cv2.COLOR_BGR2RGB)
            pixel_values = self._processor(images=rgb, return_tensors="pt").pixel_values
            with self._torch.no_grad():
                generated = self._model.generate(pixel_values, max_new_tokens=96)
            outputs.append(self._processor.batch_decode(generated, skip_special_tokens=True)[0])
        return "\n".join(outputs)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ENGINE_CLASSES: Mapping[str, type[BaseOCRRunner]] = {
    "tesseract": TesseractRunner,
    "rapidocr": RapidOCRRunner,
    "easyocr": EasyOCRRunner,
    "paddleocr": PaddleOCRRunner,
    "trocr_handwritten": TrOCRRunner,
}

_ENGINE_CACHE: dict[str, BaseOCRRunner] = {}


def build_engine(name: str) -> BaseOCRRunner:
    """Construct (and cache) an engine by contract name."""
    if name not in ENGINE_CLASSES:
        raise EngineUnavailableError(
            f"unknown engine {name!r}; choose from {sorted(ENGINE_CLASSES)}"
        )
    if name not in _ENGINE_CACHE:
        _ENGINE_CACHE[name] = ENGINE_CLASSES[name]()
    return _ENGINE_CACHE[name]


def engine_report() -> list[dict[str, Any]]:
    """Availability table for the CLI ``--list-engines`` flag and the report."""
    rows: list[dict[str, Any]] = []
    for name, cls in ENGINE_CLASSES.items():
        try:
            available = cls.is_available()
        except Exception as exc:  # pragma: no cover - defensive
            available = False
        instance = cls()
        rows.append(
            {
                "engine": name,
                "available": bool(available),
                "line_level": cls.line_level,
                "reason": instance.availability_reason(),
            }
        )
    return rows


def available_engines() -> list[str]:
    """Names of engines that can actually run here, in registry order."""
    return [row["engine"] for row in engine_report() if row["available"]]


def resolve_requested_engines(
    requested: list[str] | None,
    fallback_to_available: bool = True,
) -> list[str]:
    """Turn a CLI engine list into runnable engines, failing loudly if empty.

    A missing dependency is an environment problem, not a silent reason to
    produce an empty results file: Track 2 would otherwise report a perfect CER
    on zero characters.
    """
    if not requested:
        return available_engines() if fallback_to_available else []
    resolved: list[str] = []
    missing: list[str] = []
    for name in requested:
        if name not in ENGINE_CLASSES:
            raise EngineUnavailableError(f"unknown engine {name!r}")
        runner = build_engine(name)
        if runner.is_available():
            resolved.append(name)
        else:
            missing.append(f"{name} ({runner.availability_reason()})")
    if missing:
        raise EngineUnavailableError(
            "requested OCR engines are unavailable: " + "; ".join(missing)
        )
    return resolved


def clear_engine_cache() -> None:
    """Release cached models (used by tests to keep memory flat)."""
    _ENGINE_CACHE.clear()


RunnerFactory = Callable[[str], BaseOCRRunner]
