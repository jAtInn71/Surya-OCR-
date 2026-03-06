"""
ai_extractor.py
===============
Sends Surya OCR text to an AI model (OpenAI or Google Gemini) and returns
structured PO data in the same dict shape as data_extractor.extract_po_data().

Supported providers
-------------------
  groq    – llama-3.3-70b-versatile (FREE, 14 400 req/day, very fast)
  openai  – GPT-4o-mini or any OpenAI chat model
  gemini  – gemini-2.0-flash (free tier) or any Gemini model

Usage
-----
    from ai_extractor import extract_po_data_ai
    result = extract_po_data_ai(ocr_text, provider="openai",
                                 api_key="sk-...", model="gpt-4o-mini")
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

log = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a purchase-order data extraction expert.
The user will supply raw OCR text from a PDF purchase order.
Extract every field you can find and return ONLY a single valid JSON object — no markdown, no explanation.

Required JSON schema (use null for missing fields):
{
  "po": "string – PO / order number",
  "supplierNo": "string",
  "customerName": "string",
  "customerNo": "string",
  "buyerName": "string",
  "email": "string",
  "phoneNumber": "string",
  "warehouse": "string",
  "storeNumber": "string",
  "orderDate": "YYYY-MM-DD or null",
  "printDate": "YYYY-MM-DD or null",
  "scheduleShipDate": "YYYY-MM-DD or null",
  "desiredShipDate": "YYYY-MM-DD or null",
  "freightTerms": "string",
  "paymentTerms": "string",
  "grossWeight": "string",
  "workgroup": "string",
  "marketSegment": "string",
  "overallPrice": number,
  "oneTimeDiscount": number,
  "currency": "string",
  "billingAddress": {
    "name": "string", "address1": "string", "address2": "string",
    "city": "string", "state": "string", "zip": "string", "country": "string"
  },
  "shipToAddress": {
    "name": "string", "address1": "string", "address2": "string",
    "city": "string", "state": "string", "zip": "string", "country": "string"
  },
  "items": [
    {
      "lineNo": number, "sku": "string", "description": "string",
      "qty": number, "uom": "string", "unitPrice": number, "lineTotal": number
    }
  ]
}

Rules:
- Return ONLY the JSON object, nothing else.
- Dates must be YYYY-MM-DD format, or null if not found.
- Numeric fields (overallPrice, oneTimeDiscount, qty, unitPrice, lineTotal) must be numbers, not strings.
- If a field is not found, use null (not empty string).
- items must be an array (empty array [] if no line items found).
"""

_USER_TEMPLATE = "Extract all PO data from this OCR text:\n\n{ocr_text}"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json_response(raw: str) -> dict:
    """Extract JSON from model response, stripping any markdown fences."""
    # Strip ```json ... ``` fences if present
    clean = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean.strip())
    try:
        data = json.loads(clean)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AI returned invalid JSON: {exc}\n\nRaw response:\n{raw[:500]}") from exc
    return data


def _post_process(data: dict) -> dict:
    """Normalise types and add _validation stub to match local extractor shape."""
    # Ensure numeric fields are actually numbers
    for field in ("overallPrice", "oneTimeDiscount"):
        v = data.get(field)
        if v is None:
            data[field] = 0.0
        else:
            try:
                data[field] = float(v)
            except (TypeError, ValueError):
                data[field] = 0.0

    # Ensure items is a list
    if not isinstance(data.get("items"), list):
        data["items"] = []

    for item in data["items"]:
        for num_field in ("qty", "unitPrice", "lineTotal"):
            try:
                item[num_field] = float(item.get(num_field) or 0)
            except (TypeError, ValueError):
                item[num_field] = 0.0

    # Replace None with "" for string fields so UI doesn't show "None"
    _str_fields = (
        "po", "supplierNo", "customerName", "customerNo", "buyerName",
        "email", "phoneNumber", "warehouse", "storeNumber",
        "freightTerms", "paymentTerms", "grossWeight",
        "workgroup", "marketSegment", "currency",
        "orderDate", "printDate", "scheduleShipDate", "desiredShipDate",
    )
    for f in _str_fields:
        if data.get(f) is None:
            data[f] = ""

    for addr_key in ("billingAddress", "shipToAddress"):
        addr = data.get(addr_key)
        if not isinstance(addr, dict):
            data[addr_key] = {}
        else:
            for k, v in addr.items():
                if v is None:
                    addr[k] = ""

    # Minimal validation (mirrors data_extractor output shape)
    errors, warnings = [], []
    if not data.get("po"):
        errors.append("PO number not found")
    if not data.get("overallPrice"):
        warnings.append("Total amount is 0 or missing")

    data["_validation"] = {"errors": errors, "warnings": warnings}
    return data


# ── Groq ─────────────────────────────────────────────────────────────────────

def _call_groq(ocr_text: str, api_key: str, model: str) -> dict:
    from groq import Groq
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": _USER_TEMPLATE.format(ocr_text=ocr_text)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or ""
    log.info("Groq tokens used: %s", response.usage)
    return _parse_json_response(raw)


# ── OpenAI ────────────────────────────────────────────────────────────────────

def _call_openai(ocr_text: str, api_key: str, model: str) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": _USER_TEMPLATE.format(ocr_text=ocr_text)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or ""
    log.info("OpenAI tokens used: %s", response.usage)
    return _parse_json_response(raw)


# ── Gemini ────────────────────────────────────────────────────────────────────

def _call_gemini(ocr_text: str, api_key: str, model: str) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    full_prompt = _SYSTEM_PROMPT + "\n\n" + _USER_TEMPLATE.format(ocr_text=ocr_text)
    response = client.models.generate_content(
        model=model,
        contents=full_prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    raw = response.text or ""
    return _parse_json_response(raw)


# ── Public API ────────────────────────────────────────────────────────────────

def extract_po_data_ai(
    ocr_text: str,
    provider: str = "openai",
    api_key: str = "",
    model: str = "",
) -> dict[str, Any]:
    """
    Extract PO fields from OCR text using an AI model API.

    Parameters
    ----------
    ocr_text : Raw OCR text from Surya.
    provider : 'openai' or 'gemini'.
    api_key  : Provider API key.
    model    : Model name. Defaults: gpt-4o-mini (openai), gemini-2.0-flash (gemini).

    Returns
    -------
    dict matching the shape produced by data_extractor.extract_po_data().
    Returns {"error": "..."} on failure.
    """
    if not api_key:
        return {"error": "No API key provided."}
    if not ocr_text.strip():
        return {"error": "No OCR text to analyse."}

    provider = provider.lower().strip()

    try:
        if provider == "groq":
            chosen_model = model or "llama-3.3-70b-versatile"
            log.info("Calling Groq model=%s …", chosen_model)
            raw_data = _call_groq(ocr_text, api_key, chosen_model)

        elif provider == "openai":
            chosen_model = model or "gpt-4o-mini"
            log.info("Calling OpenAI model=%s …", chosen_model)
            raw_data = _call_openai(ocr_text, api_key, chosen_model)

        elif provider == "gemini":
            chosen_model = model or "gemini-2.0-flash"
            log.info("Calling Gemini model=%s …", chosen_model)
            raw_data = _call_gemini(ocr_text, api_key, chosen_model)

        else:
            return {"error": f"Unknown provider '{provider}'. Use 'groq', 'openai', or 'gemini'."}

        return _post_process(raw_data)

    except Exception as exc:
        log.error("AI extraction failed: %s", exc, exc_info=True)
        return {"error": str(exc)}
