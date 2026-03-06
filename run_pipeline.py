"""
run_pipeline.py
===============
Batch PDF → OCR → structured JSON pipeline.

Same goal as your friend's script but:
  • Uses fitz (PyMuPDF) instead of pypdfium2 for PDF → image rendering.
  • Uses the correct Surya 0.17.1 API (TaskNames, highres_images, etc.).
  • Uses your existing extract_po_data() from data_extractor.py for rich
    field extraction instead of ad-hoc regex.

Outputs
-------
  output_json/<PO>_extracted.json   – one JSON per PDF
  summary.csv                       – one row per PDF (status, PO, total …)
  error_log.json                    – list of failed files with reasons

Usage
-----
  python run_pipeline.py
  python run_pipeline.py --input my_pdfs --dpi 200
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os

import fitz                          # PyMuPDF  ← basic PDF-to-image converter
from PIL import Image

# ── Surya 0.17.1 API ──────────────────────────────────────────────────────────
from surya.detection              import DetectionPredictor
from surya.recognition            import RecognitionPredictor
from surya.foundation             import FoundationPredictor
from surya.common.surya.schema    import TaskNames

# ── Your existing rich extractor ──────────────────────────────────────────────
from data_extractor import extract_po_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  (override via CLI args if you prefer)
# ─────────────────────────────────────────────────────────────────────────────
INPUT_FOLDER = "input_pdfs"
OUTPUT_FOLDER = "output_json"
SUMMARY_CSV   = "summary.csv"
ERROR_LOG     = "error_log.json"
DPI           = 150          # 150 is fast; use 200+ for tiny printed text
MAX_IMG_DIM   = 2000         # shrink pages larger than this (px) to save RAM


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADING  (done once for the whole batch)
# ─────────────────────────────────────────────────────────────────────────────
def load_models():
    """Load Surya 0.17.1 models.  Auto-detects CUDA / MPS / CPU."""
    log.info("Loading Surya OCR models …")
    foundation = FoundationPredictor()          # no device= arg in v0.17
    detector   = DetectionPredictor()
    recognizer = RecognitionPredictor(foundation)
    log.info("Surya models ready.")
    return detector, recognizer


# ─────────────────────────────────────────────────────────────────────────────
#  PDF → PIL IMAGE  (PyMuPDF – the "basic PDF to image converter" you asked for)
# ─────────────────────────────────────────────────────────────────────────────
def pdf_page_to_pil(page: fitz.Page, dpi: int = DPI) -> Image.Image:
    zoom = dpi / 72.0
    pix  = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    # Shrink huge pages so we don't run out of RAM
    if max(img.size) > MAX_IMG_DIM:
        ratio = MAX_IMG_DIM / max(img.size)
        img = img.resize(
            (int(img.width * ratio), int(img.height * ratio)),
            Image.LANCZOS,
        )
    return img


# ─────────────────────────────────────────────────────────────────────────────
#  OCR ONE PDF  →  plain text
# ─────────────────────────────────────────────────────────────────────────────
def ocr_pdf(pdf_path: str, detector, recognizer, dpi: int = DPI) -> str:
    """
    Render every page of a PDF to an image, run Surya OCR, and
    return all pages joined by PAGE BREAK markers.
    """
    doc = fitz.open(pdf_path)
    page_texts: list[str] = []

    # Collect images for all pages first (enables batch OCR)
    images: list[Image.Image] = []
    native_texts: list[str]   = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)

        # Fast path: if the page already has a native text layer, skip OCR
        native = page.get_text("text").strip()
        if len(native) > 80:
            native_texts.append((page_num, native))
            continue

        images.append((page_num, pdf_page_to_pil(page, dpi)))

    # Batch OCR all image-only pages in one model call (much faster than 1-by-1)
    if images:
        pil_imgs = [img for _, img in images]
        results  = recognizer(
            pil_imgs,
            task_names=[TaskNames.ocr_with_boxes],   # required in v0.17
            det_predictor=detector,
            highres_images=pil_imgs,                 # required for accuracy
            math_mode=False,
        )
        for idx, (page_num, _) in enumerate(images):
            text = "\n".join(
                line.text for line in results[idx].text_lines if line.text.strip()
            )
            native_texts.append((page_num, text))

    # Re-sort by page number and join
    native_texts.sort(key=lambda x: x[0])
    full_text = "\n--- PAGE BREAK ---\n".join(t for _, t in native_texts)
    doc.close()
    return full_text


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(input_folder: str, output_folder: str, dpi: int) -> None:
    os.makedirs(output_folder, exist_ok=True)

    pdf_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".pdf")]
    if not pdf_files:
        log.warning("No PDF files found in '%s'", input_folder)
        return

    log.info("Found %d PDF(s) in '%s'", len(pdf_files), input_folder)

    detector, recognizer = load_models()

    summary_rows: list[list] = []
    errors:       list[dict] = []

    for filename in pdf_files:
        log.info("[PROCESSING] %s", filename)
        pdf_path = os.path.join(input_folder, filename)

        try:
            # Step 1: OCR
            full_text = ocr_pdf(pdf_path, detector, recognizer, dpi)

            # Step 2: Structured extraction (uses your data_extractor.py)
            data = extract_po_data(full_text)

            po_number = data.get("po") or "UNKNOWN"

            # Step 3: Save JSON
            json_name = f"{po_number}_extracted.json"
            json_path = os.path.join(output_folder, json_name)
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(data, jf, indent=2, ensure_ascii=False)

            summary_rows.append([
                filename,
                po_number,
                data.get("customerName", ""),
                data.get("overallPrice", 0.0),
                "SUCCESS",
            ])
            log.info("[SUCCESS] %s  →  %s", filename, json_name)

        except Exception as exc:
            log.error("[FAILED] %s: %s", filename, exc)
            errors.append({"filename": filename, "reason": str(exc)})
            summary_rows.append([filename, "N/A", "N/A", 0, "FAILED"])

    # Save CSV summary
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "po_number", "customer_name", "total_amount", "status"])
        writer.writerows(summary_rows)
    log.info("Summary saved → %s", SUMMARY_CSV)

    # Save error log
    with open(ERROR_LOG, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    log.info("Error log saved → %s", ERROR_LOG)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch PDF OCR + PO extraction")
    parser.add_argument("--input",  default=INPUT_FOLDER,  help="Folder with input PDFs")
    parser.add_argument("--output", default=OUTPUT_FOLDER, help="Folder for output JSONs")
    parser.add_argument("--dpi",    default=DPI, type=int, help="Render DPI (default 150)")
    args = parser.parse_args()

    run_pipeline(args.input, args.output, args.dpi)
