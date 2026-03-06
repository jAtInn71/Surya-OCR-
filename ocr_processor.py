"""
ocr_processor.py  –  PDF → image (PyMuPDF) → text (Surya OCR).

Pipeline
────────
1. PyMuPDF renders every PDF page to a PIL RGB image  ← PDF-to-image ONLY.
2. Surya OCR reads ALL text from those images          ← 100% neural OCR.
   No native-text fast path — Surya handles everything.

Device selection (auto)
────────────────────────
Priority: CUDA GPU  →  Apple MPS  →  CPU
Set TORCH_DEVICE env var to override (e.g. "cpu", "cuda", "mps").

Surya models are loaded lazily and cached for the process lifetime.
"""

from __future__ import annotations
import os
import logging
from pathlib import Path
from typing import Union

log = logging.getLogger(__name__)

# ── Force CPU — GPU skipped (no VRAM available) ──────────────────────────────
TORCH_DEVICE = "cpu"
os.environ["TORCH_DEVICE"] = TORCH_DEVICE  # tell surya before it imports torch
log.info("Device: CPU (forced — GPU not used).")

import fitz          # PyMuPDF
from PIL import Image

# ── Surya OCR ─────────────────────────────────────────────────────────────────
_surya_available = False
_det_predictor   = None
_rec_predictor   = None
_foundation_pred = None

try:
    from surya.detection           import DetectionPredictor
    from surya.recognition         import RecognitionPredictor
    from surya.foundation          import FoundationPredictor
    from surya.common.surya.schema import TaskNames
    _surya_available = True
    log.info("Surya OCR available — device: %s", TORCH_DEVICE)
except ImportError as _e:
    log.warning("surya-ocr not importable (%s). Run: pip install surya-ocr", _e)


def _get_surya_predictors():
    """Lazily load Surya models (downloads once from HuggingFace Hub)."""
    global _det_predictor, _rec_predictor, _foundation_pred
    if _rec_predictor is None:
        log.info("Loading Surya OCR models on %s …", TORCH_DEVICE)
        _foundation_pred = FoundationPredictor()
        _det_predictor   = DetectionPredictor()
        _rec_predictor   = RecognitionPredictor(_foundation_pred)
        log.info("Surya OCR models ready.")
    return _det_predictor, _rec_predictor


# ── Helpers ───────────────────────────────────────────────────────────────────

# Cap rendered image to this max side length (px) — avoids huge GPU tensors.
_MAX_IMAGE_DIM = 2000


def _page_to_pil(page: fitz.Page, dpi: int = 150) -> Image.Image:
    """Render a PDF page to a PIL RGB image at the given DPI."""
    zoom = dpi / 72.0
    pix  = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    # Shrink very large pages so the GPU doesn't OOM on 4 GB VRAM
    if max(img.size) > _MAX_IMAGE_DIM:
        ratio = _MAX_IMAGE_DIM / max(img.size)
        img = img.resize(
            (int(img.width * ratio), int(img.height * ratio)),
            Image.LANCZOS,
        )
    return img


def _surya_ocr_image(pil_img: Image.Image) -> str:
    """Run Surya OCR on one PIL image; return plain text."""
    det_pred, rec_pred = _get_surya_predictors()
    results = rec_pred(
        [pil_img],
        task_names=[TaskNames.ocr_with_boxes],
        det_predictor=det_pred,
        highres_images=[pil_img],
        math_mode=False,
    )
    if not results:
        return ""
    return "\n".join(
        line.text for line in results[0].text_lines if line.text.strip()
    )


# ── Public API ────────────────────────────────────────────────────────────────

def extract_text_from_pdf_bytes(
    pdf_bytes: bytes,
    language: str = "en",
    dpi: int = 150,
    progress_callback=None,
) -> str:
    """
    Extract text from a PDF — 100% via Surya OCR.

    Pipeline
    --------
    1. PyMuPDF renders every page to a PIL RGB image  (PDF-to-image ONLY).
    2. All images are sent to Surya OCR in ONE batch call — Surya reads all text.
    3. Pages joined by '--- PAGE BREAK ---' markers.

    Parameters
    ----------
    pdf_bytes         : Raw PDF bytes.
    language          : Language hint (reserved for future use).
    dpi               : Render resolution (default 150; raise to 200+ for
                        very small printed text).
    progress_callback : Optional callable(done, total, phase) for UI progress.

    Returns
    -------
    str  Full OCR text, pages separated by '--- PAGE BREAK ---'.
    """
    if not _surya_available:
        raise RuntimeError(
            "surya-ocr is not installed. Run: pip install surya-ocr"
        )

    doc     = fitz.open(stream=pdf_bytes, filetype="pdf")
    n_pages = len(doc)

    # ── Phase 1: PyMuPDF → PIL images (PDF-to-image converter ONLY) ──────────
    # PyMuPDF is used purely to rasterize pages into images.
    # No text is read from the native layer — Surya handles all reading.
    log.info("PyMuPDF: rendering %d page(s) to images at %d DPI …", n_pages, dpi)
    pil_images: list[Image.Image] = []
    for idx in range(n_pages):
        pil_images.append(_page_to_pil(doc[idx], dpi=dpi))
        log.info("Page %d rendered to image.", idx + 1)
        if progress_callback:
            progress_callback(idx + 1, n_pages, phase="render")
    doc.close()

    # ── Phase 2: Surya OCR reads ALL text from ALL images ────────────────────
    det_pred, rec_pred = _get_surya_predictors()
    log.info("Surya OCR: reading text from %d page image(s) in one batch …", n_pages)

    import torch as _torch
    try:
        _amp_ctx = (
            _torch.cuda.amp.autocast(dtype=_torch.float16)
            if TORCH_DEVICE == "cuda"
            else _torch.cpu.amp.autocast(enabled=False)
        )
        with _torch.inference_mode(), _amp_ctx:
            results = rec_pred(
                pil_images,
                task_names=[TaskNames.ocr_with_boxes] * n_pages,
                det_predictor=det_pred,
                highres_images=pil_images,
                math_mode=False,
            )
    except Exception as exc:
        log.error("Batch Surya OCR failed (%s). Falling back to page-by-page …", exc)
        results = []
        for idx, pil_img in enumerate(pil_images):
            try:
                text = _surya_ocr_image(pil_img)
            except Exception as exc2:
                log.error("Page %d Surya failed — %s", idx + 1, exc2)
                text = ""
            # Wrap plain text in a simple result-like object so Phase 3 is uniform
            _r = type("_R", (), {"text_lines": [], "_text": text})()
            results.append(_r)
            if progress_callback:
                progress_callback(idx + 1, n_pages, phase="ocr")

    # ── Phase 3: assemble final text ──────────────────────────────────────────
    page_texts: list[str] = []
    for idx, res in enumerate(results):
        if hasattr(res, "text_lines") and res.text_lines:
            text = "\n".join(l.text for l in res.text_lines if l.text.strip())
        else:
            text = getattr(res, "_text", "")
        log.info("Surya — page %d: %d chars extracted.", idx + 1, len(text))
        if progress_callback:
            progress_callback(idx + 1, n_pages, phase="ocr")
        if text.strip():
            page_texts.append(text)

    full_text = "\n\n--- PAGE BREAK ---\n\n".join(page_texts)
    log.info("Surya OCR complete: %d chars across %d page(s).", len(full_text), len(page_texts))
    return full_text


def extract_text_from_pdf_path(pdf_path: Union[str, Path],
                                language: str = "en",
                                dpi: int = 150) -> str:
    """Convenience wrapper that accepts a file-system path."""
    with open(pdf_path, "rb") as f:
        return extract_text_from_pdf_bytes(f.read(), language=language, dpi=dpi)
