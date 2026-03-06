"""
app.py  -  Surya OCR + Local PO Extractor

Pipeline:
    Upload PDF  ->  Surya OCR (GPU auto-detect)  ->  Local regex extraction  ->  Structured display

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import logging
import time
import zipfile
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

import config
from ai_extractor import extract_po_data_ai
from data_extractor import extract_po_data
from ocr_processor import TORCH_DEVICE, _surya_available, extract_text_from_pdf_bytes, _get_surya_predictors

logging.basicConfig(level=logging.INFO)

# Pre-load Surya models once at startup and cache them for the whole session.
# Without this, the first uploaded file would pay the full model-load penalty.
@st.cache_resource(show_spinner="Loading Surya OCR models on GPU…")
def _preload_models():
    if _surya_available:
        _get_surya_predictors()

_preload_models()

# --- Page config -------------------------------------------------------------
st.set_page_config(
    page_title="Surya OCR + AI Extractor",
    page_icon="magnifying glass tilted left",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CSS ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .badge {
        display: inline-block; border-radius: 999px;
        padding: .2rem .75rem; font-size: .72rem; font-weight: 700; letter-spacing: .06em;
    }
    .badge-success { background:#0f3d28; color:#3ddc84; border:1px solid #1e6842; }
    .badge-error   { background:#3d0f0f; color:#ff6b6b; border:1px solid #6b1e1e; }
    .badge-info    { background:#0d2240; color:#4da6ff; border:1px solid #1a3d6e; }
    .badge-warn    { background:#3d2d0f; color:#ffd166; border:1px solid #6b4e1e; }
    .badge-gpu     { background:#220f3d; color:#bf86ff; border:1px solid #5a1e8c; }
    .field-card {
        background:#12141f; border:1px solid #2a2d44; border-radius:10px;
        padding:.85rem 1.1rem; margin:.3rem 0;
    }
    .field-label {
        font-size:.68rem; font-weight:700; letter-spacing:.1em;
        text-transform:uppercase; color:#7c82a8; margin-bottom:.15rem;
    }
    .field-value { font-size:.95rem; color:#e2e4f5; }
    .ocr-text {
        background:#12141f; border:1px solid #2a2d44; border-radius:10px;
        padding:1rem 1.2rem; white-space:pre-wrap; word-break:break-word;
        font-family:"Courier New",monospace; font-size:.82rem;
        color:#d8daf5; line-height:1.6; max-height:400px; overflow-y:auto;
    }
    .step-bar {
        display:flex; gap:.5rem; align-items:center;
        font-size:.8rem; color:#7c82a8; margin:.75rem 0 1.2rem;
    }
    .step-done  { color:#3ddc84; font-weight:700; }
    .step-arrow { color:#444; }
    .timer-row {
        display:flex; gap:1.2rem; flex-wrap:wrap;
        margin:.6rem 0 1rem;
    }
    .timer-chip {
        display:inline-flex; align-items:center; gap:.4rem;
        background:#12141f; border:1px solid #2a2d44; border-radius:8px;
        padding:.35rem .85rem; font-size:.8rem; color:#a0a4c8;
    }
    .timer-chip b { color:#e2e4f5; }
    .timer-chip.green { border-color:#1e6842; color:#3ddc84; }
    .timer-chip.blue  { border-color:#1a3d6e; color:#4da6ff; }
    .timer-chip.total { border-color:#5a1e8c; color:#bf86ff; }
    .page-header {
        font-size:.7rem; font-weight:700; letter-spacing:.12em;
        text-transform:uppercase; color:#7c82a8;
        margin:1rem 0 .3rem; padding-left:.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Helper: render field card -----------------------------------------------
def field_card(label: str, value: Any) -> str:
    disp = str(value) if value not in (None, "", 0, 0.0) else "—"
    return (
        f'<div class="field-card">'
        f'<div class="field-label">{label}</div>'
        f'<div class="field-value">{disp}</div>'
        f"</div>"
    )


def address_block(title: str, addr: dict) -> None:
    if not addr:
        return
    parts = [
        addr.get("name", ""),
        addr.get("address1", ""),
        addr.get("address2", ""),
        f'{addr.get("city", "")} {addr.get("state", "")} {addr.get("zip", "")}'.strip(),
        addr.get("country", ""),
    ]
    lines = " | ".join(p for p in parts if p)
    st.markdown(
        f'<div class="field-card">'
        f'<div class="field-label">{title}</div>'
        f'<div class="field-value">{lines or "—"}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_extraction(data: dict, filename: str = "") -> None:
    if "error" in data:
        st.error(data["error"])
        return

    if filename:
        st.markdown(f"**{filename}**")

    # ── Validation banner ─────────────────────────────────────────────────
    val   = data.get("_validation", {})
    errs  = val.get("errors",   [])
    warns = val.get("warnings", [])
    if errs:
        st.error("**Validation errors**\n" + "\n".join(f"\u2022 {e}" for e in errs))
    elif warns:
        st.warning("**Validation warnings** (non-critical)\n"
                   + "\n".join(f"\u2022 {w}" for w in warns))
    else:
        st.success("\u2705 All validation checks passed.")

    n_errs  = len(errs)
    n_warns = len(warns)
    accuracy_color = "green" if n_errs == 0 else "blue" if n_errs <= 2 else "total"
    st.markdown(
        f'<div class="timer-row">'
        f'<span class="timer-chip {accuracy_color}">\U0001f3af Errors: <b>{n_errs}</b></span>'
        f'<span class="timer-chip">\u26a0\ufe0f Warnings: <b>{n_warns}</b></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Total Amount (prominent) ──────────────────────────────────────────
    total = data.get("overallPrice", 0.0)
    discount = data.get("oneTimeDiscount", 0.0)
    total_str = f"${total:,.2f}" if total else "—"
    disc_str  = f"${discount:,.2f}" if discount else "—"
    st.markdown(
        f'<div class="field-card" style="border-color:#1e6842;">'
        f'<div class="field-label" style="color:#3ddc84;">TOTAL AMOUNT (GROSS AMOUNT)</div>'
        f'<div class="field-value" style="font-size:1.6rem;font-weight:700;color:#3ddc84;">{total_str}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    # ── Header Fields ─────────────────────────────────────────────────────
    st.markdown("**Order Details**")
    col1, col2, col3 = st.columns(3)
    header_fields = [
        ("Order No (PO)",    "po"),
        ("Supplier No",      "supplierNo"),
        ("Customer",         "customerName"),
        ("Customer No",      "customerNo"),
        ("Buyer",            "buyerName"),
        ("Email",            "email"),
        ("Phone",            "phoneNumber"),
        ("Warehouse",        "warehouse"),
        ("Store #",          "storeNumber"),
        ("Order Date",       "orderDate"),
        ("Print Date",       "printDate"),
        ("Ship Date",        "scheduleShipDate"),
        ("Required By",      "desiredShipDate"),
        ("Freight Terms",    "freightTerms"),
        ("Payment Terms",    "paymentTerms"),
        ("Gross Weight",     "grossWeight"),
        ("Workgroup",        "workgroup"),
        ("Market Segment",   "marketSegment"),
        ("One-Time Discount","oneTimeDiscount"),
    ]
    cols = [col1, col2, col3]
    for i, (label, key) in enumerate(header_fields):
        with cols[i % 3]:
            st.markdown(field_card(label, data.get(key, "")), unsafe_allow_html=True)

    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        address_block("Bill-To Address", data.get("billingAddress", {}))
    with c2:
        address_block("Ship-To Address", data.get("shipToAddress", {}))

    st.write("")

    items = data.get("items", [])
    if items:
        st.markdown("**Line Items**")
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
        # Item total
        item_total = sum(r.get("qty", 0) * r.get("unitPrice", 0.0) for r in items)
        st.markdown(
            f'<div class="field-card" style="border-color:#1a3d6e;">'
            f'<div class="field-label" style="color:#4da6ff;">ITEM TOTAL</div>'
            f'<div class="field-value" style="font-size:1.2rem;font-weight:700;color:#4da6ff;">${item_total:,.2f}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("No line items found in document.")


def dict_to_csv_row(fname: str, data: dict) -> dict:
    val   = data.get("_validation", {})
    errs  = val.get("errors",   [])
    warns = val.get("warnings", [])
    status = "OK" if not errs else "ERRORS"
    row: dict = {
        "filename":    fname,
        "po_number":   data.get("po", ""),
        "customer_name": data.get("customerName", ""),
        "total_amount": data.get("overallPrice", 0),
        "status":      status,
        "error_count": len(errs),
        "warning_count": len(warns),
        "validation_errors": " | ".join(errs),
    }
    for k, v in data.items():
        if k in ("billingAddress", "shipToAddress"):
            for ak, av in (v or {}).items():
                row[f"{k}_{ak}"] = av
        elif k == "items":
            row["items_count"] = len(v or [])
        elif k not in ("_validation", "po", "customerName", "overallPrice"):
            row[k] = v
    return row


# --- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/scan-text.png", width=56)
    st.header("Surya OCR + AI")
    st.divider()

    if _surya_available:
        st.markdown('<span class="badge badge-success">OK Surya OCR ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-error">X Surya OCR missing</span>', unsafe_allow_html=True)
        st.warning("pip install surya-ocr")

    device_color = "badge-gpu" if TORCH_DEVICE != "cpu" else "badge-info"
    st.markdown(
        f'<span class="badge {device_color}">Device: {TORCH_DEVICE.upper()}</span>',
        unsafe_allow_html=True,
    )

    st.divider()
    dpi = st.slider("Render DPI", 100, 300, 150, 50,
                    help="Higher DPI = better OCR quality but slower.")

    # ── AI Model API ─────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### AI Model API (optional)")
    st.caption("Leave blank to use the fast local extractor. Add a key to boost accuracy with an AI model.")

    ai_provider = st.selectbox(
        "Provider",
        ["groq", "openai", "gemini"],
        index=["groq", "openai", "gemini"].index(config.AI_PROVIDER)
        if config.AI_PROVIDER in ("groq", "openai", "gemini") else 0,
    )

    _default_key = {
        "groq":   config.GROQ_API_KEY,
        "openai": config.OPENAI_API_KEY,
        "gemini": config.GEMINI_API_KEY,
    }.get(ai_provider, "")
    ai_api_key = st.text_input(
        "API Key",
        value=_default_key,
        type="password",
        placeholder="sk-...  or  AIza...",
        help="OpenAI: platform.openai.com/api-keys  |  Gemini: aistudio.google.com/apikey",
    )

    _default_models = {"groq": "llama-3.3-70b-versatile", "openai": "gpt-4o-mini", "gemini": "gemini-2.0-flash"}
    ai_model = st.text_input(
        "Model (optional)",
        value=config.AI_MODEL or _default_models.get(ai_provider, ""),
        placeholder=_default_models.get(ai_provider, ""),
        help="Leave blank to use the default model for the selected provider.",
    )

    use_ai = bool(ai_api_key.strip())
    if use_ai:
        st.markdown(
            f'<span class="badge badge-gpu">AI: {ai_provider.upper()} / {ai_model or _default_models[ai_provider]}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<span class="badge badge-info">Extraction: Local (regex)</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown(
        "**How to use**\n"
        "1. Upload one or more PDF files.\n"
        "2. (Optional) Enter an AI API key above.\n"
        "3. Click **Run Pipeline**.\n"
        "4. View or download extracted fields.",
    )
    st.caption("2026  Surya OCR · Local + AI Extractor")


# --- Title -------------------------------------------------------------------
st.title("Surya OCR - PO Data Extractor")
st.markdown(
    "Upload PDF purchase orders — **Surya OCR** extracts text, "
    "**local regex** or an **AI model API** structures the fields."
)
st.divider()

tab_single, tab_multi = st.tabs(["  Single PDF  ", "  Multiple PDFs  "])


# ===========================================================================
#  TAB 1 - SINGLE PDF
# ===========================================================================
with tab_single:
    st.subheader("Single PDF")

    uploaded = st.file_uploader(
        "Drop your PDF here or click to browse",
        type=["pdf"],
        key="single_upload",
    )

    if uploaded:
        st.markdown(
            f'<span class="badge badge-info">PDF {uploaded.name}  |  {uploaded.size // 1024} KB</span>',
            unsafe_allow_html=True,
        )
        st.write("")

        if st.button("Run Pipeline", key="single_btn",
                     use_container_width=True, type="primary"):

            if not _surya_available:
                st.error("Surya OCR is not installed. Run:  pip install surya-ocr")
                st.stop()

            pdf_bytes = uploaded.read()
            t_total_start = time.time()

            # ── Step 1: OCR with per-page progress bar ───────────────────
            st.markdown("**Step 1 / 2 — Surya OCR**")
            import fitz as _fitz
            _doc_probe = _fitz.open(stream=pdf_bytes, filetype="pdf")
            n_pages = len(_doc_probe)
            _doc_probe.close()

            _progress_bar   = st.progress(0.0, text=f"Starting OCR on {n_pages} page(s) …")
            _status_text    = st.empty()
            _ocr_phase_done = {"render": 0, "ocr": 0}

            def _ocr_progress(done: int, total: int, phase: str = "ocr"):
                _ocr_phase_done[phase] = done
                frac  = min(done / max(total, 1), 1.0)
                label = (
                    f"Rendering page {done}/{total} …"
                    if phase == "render"
                    else f"OCR page {done}/{total} … ({frac*100:.0f}%)"
                )
                _progress_bar.progress(frac, text=label)
                _status_text.caption(label)

            t_ocr_start = time.time()
            ocr_text    = extract_text_from_pdf_bytes(pdf_bytes, dpi=dpi,
                                                      progress_callback=_ocr_progress)
            ocr_elapsed = time.time() - t_ocr_start

            _progress_bar.progress(1.0, text="OCR complete ✓")
            _status_text.empty()

            st.markdown(
                f'<div class="timer-row">'
                f'<span class="timer-chip green">⏱ OCR&nbsp;<b>{ocr_elapsed:.1f}s</b></span>'
                f'<span class="timer-chip">📄 {n_pages} page(s)</span>'
                f'<span class="timer-chip">📝 {len(ocr_text):,} chars</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if not ocr_text.strip():
                st.error("OCR returned no text. Try a higher DPI or check the PDF.")
                st.stop()

            # ── Show full OCR text per page ──────────────────────────────────
            pages = ocr_text.split("\n\n--- PAGE BREAK ---\n\n")
            with st.expander(
                f"📝 Surya OCR Output — {n_pages} page(s) · {len(ocr_text):,} chars · {ocr_elapsed:.1f}s",
                expanded=True,
            ):
                ocr_dl_col, _ = st.columns([1, 3])
                with ocr_dl_col:
                    st.download_button(
                        "⬇ Download OCR text",
                        data=ocr_text.encode("utf-8"),
                        file_name=f"{uploaded.name.rsplit('.', 1)[0]}_ocr.txt",
                        mime="text/plain",
                        key="single_ocr_dl",
                    )
                for pg_i, pg_text in enumerate(pages, start=1):
                    st.markdown(
                        f'<div class="page-header">Page {pg_i} of {len(pages)}'  
                        f' &nbsp;&middot;&nbsp; {len(pg_text):,} chars</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="ocr-text">{pg_text.strip()}</div>',
                        unsafe_allow_html=True,
                    )

            # ── Step 2: Field extraction (AI or local) ───────────────────
            _engine_label = (
                f"AI ({ai_provider.upper()} / {ai_model or _default_models.get(ai_provider, '')})"
                if use_ai else "Local Regex"
            )
            st.markdown(f"**Step 2 / 2 — Field Extraction ({_engine_label})**")
            _ai_bar = st.progress(0.0, text="Extracting fields …")
            t_ai_start = time.time()
            if use_ai:
                result = extract_po_data_ai(
                    ocr_text,
                    provider=ai_provider,
                    api_key=ai_api_key,
                    model=ai_model,
                )
            else:
                result = extract_po_data(ocr_text)
            ai_elapsed = time.time() - t_ai_start
            _ai_bar.progress(1.0, text="Extraction done \u2713")

            total_elapsed = time.time() - t_total_start
            st.markdown(
                f'<div class="timer-row">'
                f'<span class="timer-chip blue">\u23f1 Extract&nbsp;<b>{ai_elapsed:.1f}s</b></span>'
                f'<span class="timer-chip total">\U0001f3c1 Total&nbsp;<b>{total_elapsed:.1f}s</b></span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if "error" in result:
                st.error(result["error"])
                st.stop()

            st.success(f"\u2705 Complete in {total_elapsed:.1f}s — OCR {ocr_elapsed:.1f}s · Extract {ai_elapsed:.2f}s")
            st.divider()

            render_extraction(result, filename=uploaded.name)

            st.divider()

            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    "Download JSON",
                    data=json.dumps(result, indent=2, ensure_ascii=False).encode(),
                    file_name=f"{uploaded.name.rsplit('.', 1)[0]}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with c2:
                row = dict_to_csv_row(uploaded.name, result)
                csv_str = pd.DataFrame([row]).to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    data=csv_str.encode(),
                    file_name=f"{uploaded.name.rsplit('.', 1)[0]}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ===========================================================================
#  TAB 2 - MULTIPLE PDFs
# ===========================================================================
with tab_multi:
    st.subheader("Multiple PDFs")
    st.caption("Each PDF is OCR-processed and fields extracted locally. Download all results.")

    uploaded_files = st.file_uploader(
        "Drop PDFs here or click to browse",
        type=["pdf"],
        key="multi_upload",
        accept_multiple_files=True,
    )

    if uploaded_files:
        n = len(uploaded_files)
        total_kb = sum(f.size for f in uploaded_files) // 1024
        st.markdown(
            f'<span class="badge badge-info">{n} file selected  |  {total_kb} KB total</span>',
            unsafe_allow_html=True,
        )
        st.write("")

        if st.button("Run Pipeline on All", key="multi_btn",
                     use_container_width=True, type="primary"):

            if not _surya_available:
                st.error("Surya OCR is not installed. Run:  pip install surya-ocr")
                st.stop()

            all_results: list[tuple[str, dict]] = []
            error_log:   list[dict]              = []
            overall    = st.progress(0.0, text="Starting …")
            t_batch_start = time.time()

            for idx, f in enumerate(uploaded_files):
                overall.progress(idx / n, text=f"File {idx + 1}/{n}: {f.name} …")

                with st.expander(f"📄 {f.name}", expanded=True):
                    try:
                        import fitz as _fitz
                        _raw = f.read()
                        _dp  = _fitz.open(stream=_raw, filetype="pdf")
                        _np  = len(_dp); _dp.close()

                        _pg_bar  = st.progress(0.0, text=f"OCR: 0/{_np} pages …")
                        _pg_info = st.empty()

                        def _cb(done: int, total: int, phase: str = "ocr"):
                            frac  = min(done / max(total, 1), 1.0)
                            label = (
                                f"Rendering {done}/{total}" if phase == "render"
                                else f"OCR {done}/{total} ({frac*100:.0f}%)"
                            )
                            _pg_bar.progress(frac, text=label)
                            _pg_info.caption(label)

                        t_ocr = time.time()
                        ocr_text = extract_text_from_pdf_bytes(_raw, dpi=dpi,
                                                               progress_callback=_cb)
                        ocr_s = time.time() - t_ocr
                        _pg_bar.progress(1.0, text="OCR done ✓")
                        _pg_info.empty()

                        # Always show full OCR text with per-page breakdown
                        if ocr_text.strip():
                            _pages = ocr_text.split("\n\n--- PAGE BREAK ---\n\n")
                            with st.expander(
                                f"📝 OCR Output — {len(_pages)} page(s) · {len(ocr_text):,} chars · {ocr_s:.1f}s",
                                expanded=False,
                            ):
                                st.download_button(
                                    "⬇ Download OCR text",
                                    data=ocr_text.encode("utf-8"),
                                    file_name=f"{f.name.rsplit('.', 1)[0]}_ocr.txt",
                                    mime="text/plain",
                                    key=f"ocr_dl_{idx}",
                                )
                                for _pi, _pt in enumerate(_pages, start=1):
                                    st.markdown(
                                        f'<div class="page-header">Page {_pi}'  
                                        f' &nbsp;&middot;&nbsp; {len(_pt):,} chars</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown(
                                        f'<div class="ocr-text">{_pt.strip()}</div>',
                                        unsafe_allow_html=True,
                                    )

                        if not ocr_text.strip():
                            raise ValueError("OCR returned no text.")

                        t_ai = time.time()
                        if use_ai:
                            result = extract_po_data_ai(
                                ocr_text,
                                provider=ai_provider,
                                api_key=ai_api_key,
                                model=ai_model,
                            )
                        else:
                            result = extract_po_data(ocr_text)
                        ai_s = time.time() - t_ai

                        if "error" in result:
                            raise ValueError(result["error"])

                        all_results.append((f.name, result))
                        render_extraction(result)
                        _po_num    = str(result.get("po", "")).strip().replace("/", "-").replace(" ", "_")
                        _json_stem = f"{_po_num}_extracted" if _po_num else f.name.rsplit(".", 1)[0]
                        _export    = {k: v for k, v in result.items() if k != "_validation"}
                        st.download_button(
                            f"\u2b07 {_json_stem}.json",
                            data=json.dumps(_export, indent=2, ensure_ascii=False).encode(),
                            file_name=f"{_json_stem}.json",
                            mime="application/json",
                            key=f"json_dl_{idx}",
                        )
                        st.markdown(
                            f'<div class="timer-row">'
                            f'<span class="timer-chip green">OCR <b>{ocr_s:.1f}s</b></span>'
                            f'<span class="timer-chip blue">Extract <b>{ai_s:.2f}s</b></span>'
                            f'<span class="timer-chip total">Total <b>{ocr_s+ai_s:.1f}s</b></span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    except Exception as exc:
                        st.markdown(
                            f'<span class="badge badge-error">Failed: {exc}</span>',
                            unsafe_allow_html=True,
                        )
                        error_log.append({"filename": f.name, "error": str(exc)})

            batch_total = time.time() - t_batch_start
            overall.progress(1.0, text=f"All done in {batch_total:.1f}s ✓")

            if all_results or error_log:
                st.divider()
                st.markdown("### Bulk Downloads")

                dl_cols = st.columns(3)

                if all_results:
                    zip_buf = io.BytesIO()
                    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                        for fname, data in all_results:
                            zf.writestr(
                                f"{fname.rsplit('.', 1)[0]}.json",
                                json.dumps(data, indent=2, ensure_ascii=False).encode(),
                            )
                    with dl_cols[0]:
                        st.download_button(
                            "Download ZIP of JSONs",
                            data=zip_buf.getvalue(),
                            file_name=f"po_json_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                            mime="application/zip",
                            use_container_width=True,
                        )

                    rows = [dict_to_csv_row(fname, data) for fname, data in all_results]
                    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode()
                    with dl_cols[1]:
                        st.download_button(
                            "Download CSV Summary",
                            data=csv_bytes,
                            file_name=f"po_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                if error_log:
                    err_csv = pd.DataFrame(error_log).to_csv(index=False).encode()
                    with dl_cols[2]:
                        st.download_button(
                            "Download Error Log",
                            data=err_csv,
                            file_name="error_log.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                    st.warning(
                        f"{len(error_log)} file(s) failed. Download the error log for details."
                    )
