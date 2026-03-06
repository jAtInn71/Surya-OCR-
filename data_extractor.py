"""
data_extractor.py
=================
Extracts structured PO data from Surya OCR text.

Handles two Surya OCR layout patterns:

  PATTERN A – Block (all labels first, then matching values):
      PO no
      Delivery date
      PO print date
      300231846         <- value for "PO no"
      09Feb2026         <- value for "Delivery date"
      30Jan2026         <- value for "PO print date"

      Supplier
      Buyer Name
      Buyer Email
      V0003568          <- value for "Supplier"
      Mofe Itiola       <- value for "Buyer Name"
      Mofe.Itiola@...   <- value for "Buyer Email"

  PATTERN B – Inline (label: value on same line):
      Payment terms: Net 30
      Freight terms: Collect

  PATTERN C – Address block (triggered by "Ship To:" / "Bill To:"):
      Ship To:
      BONEFISH GRILL #0706
      5920 Kingstowne Town Ctr
      GENERAL DELIVERY
      Kingstowne VA 22315
      UNITED STATES

  PATTERN D – TriMark item row (multi-column):
      1  GRAL-72D3  BONEFISH GRILL...  FOOD WARMER...  1  EA  10003578  1143.50  EA  0.00  09Feb2026  1143.50
      Concept =BONEFISH
      Description = BONEFISH GRILL
"""

from __future__ import annotations

import logging
import re
from typing import Any

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA",
    "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT",
    "VA","WA","WV","WI","WY","DC",
}

_MONTHS = {
    "jan":"01","feb":"02","mar":"03","apr":"04","may":"05","jun":"06",
    "jul":"07","aug":"08","sep":"09","oct":"10","nov":"11","dec":"12",
}

_DATE_FIELDS = {"orderDate", "printDate", "scheduleShipDate", "desiredShipDate"}

# ─────────────────────────────────────────────────────────────────────────────
#  LABEL MAP
#  Maps lowercase label text to internal field name.
#  NOTE: "purchase order" (alone) is intentionally NOT here — it is a page
#  title and corrupts the label queue when treated as a label.
# ─────────────────────────────────────────────────────────────────────────────
_LABEL_MAP: dict[str, str] = {
    # PO / order number
    "po no":                 "po",
    "po no.":                "po",
    "po number":             "po",
    "po #":                  "po",
    "p.o. number":           "po",
    "p.o. no":               "po",
    "p.o.":                  "po",
    "order no":              "po",
    "order no.":             "po",
    "order number":          "po",
    "purchase order no":     "po",
    "purchase order number": "po",
    "purchase order no.":    "po",
    "requisition no":        "po",
    "req no":                "po",
    "p/o":                   "po",
    "p/o no":                "po",

    # Supplier / vendor
    "supplier":              "supplierNo",
    "supplier no":           "supplierNo",
    "supplier no.":          "supplierNo",
    "supplier number":       "supplierNo",
    "vendor":                "supplierNo",
    "vendor no":             "supplierNo",
    "vendor number":         "supplierNo",
    "vendor code":           "supplierNo",
    "vendor id":             "supplierNo",

    # Customer
    "customer":              "customerName",
    "customer name":         "customerName",
    "customer no":           "customerNo",
    "customer number":       "customerNo",
    "account":               "customerNo",
    "account no":            "customerNo",

    # Dates
    "date":                  "orderDate",
    "order date":            "orderDate",
    "po date":               "orderDate",
    "po print date":         "printDate",
    "print date":            "printDate",
    "printed":               "printDate",
    "printed date":          "printDate",
    "ship date":             "scheduleShipDate",
    "ship by":               "scheduleShipDate",
    "ship by date":          "scheduleShipDate",
    "scheduled ship date":   "scheduleShipDate",
    "scheduled ship":        "scheduleShipDate",
    "delivery date":         "desiredShipDate",
    "required by":           "desiredShipDate",
    "required date":         "desiredShipDate",
    "need date":             "desiredShipDate",
    "due date":              "desiredShipDate",
    "requested date":        "desiredShipDate",
    "need by":               "desiredShipDate",
    "need by date":          "desiredShipDate",

    # Buyer
    "buyer":                 "buyerName",
    "buyer name":            "buyerName",
    "ordered by":            "buyerName",
    "contact":               "buyerName",
    "contact name":          "buyerName",
    "rep":                   "buyerName",
    "sales rep":             "buyerName",
    "attn":                  "buyerName",
    "attention":             "buyerName",
    "prepared by":           "buyerName",

    # Email
    "email":                 "email",
    "email address":         "email",
    "e-mail":                "email",
    "e-mail address":        "email",
    "buyer email":           "email",
    "buyer e-mail":          "email",

    # Phone
    "phone":                 "phoneNumber",
    "phone number":          "phoneNumber",
    "telephone":             "phoneNumber",
    "tel":                   "phoneNumber",
    "contact #":             "phoneNumber",
    "contact#":              "phoneNumber",
    "fax":                   "faxNumber",

    # Terms
    "freight terms":         "freightTerms",
    "freight":               "freightTerms",
    "shipping terms":        "freightTerms",
    "fob":                   "freightTerms",
    "delivery terms":        "deliveryTerms",
    "payment terms":         "paymentTerms",
    "pay terms":             "paymentTerms",
    "terms":                 "paymentTerms",
    "delivery method":       "deliveryMethod",
    "currency":              "currency",
    "revision no":           "revisionNo",

    # Amounts — NOTE: "order total" removed to avoid currency-code-as-value bug
    "gross amount":          "overallPrice",
    "gross total":           "overallPrice",
    "net amount":            "overallPrice",
    "invoice total":         "overallPrice",
    "total amount":          "overallPrice",
    "grand total":           "overallPrice",
    "amount due":            "overallPrice",
    "balance due":           "overallPrice",
    "subtotal":              "subtotal",
    "sub total":             "subtotal",
    "sub-total":             "subtotal",
    "discount":              "oneTimeDiscount",
    "one time discount":     "oneTimeDiscount",

    # Store / segment / routing
    "store":                 "storeNumber",
    "store no":              "storeNumber",
    "store number":          "storeNumber",
    "store #":               "storeNumber",
    "market segment":        "marketSegment",
    "segment":               "marketSegment",
    "ms":                    "marketSegment",
    "workgroup":             "workgroup",
    "work group":            "workgroup",
    "department":            "workgroup",
    "dept":                  "workgroup",
    "origin state":          "originationLocation",
    "origination":           "originationLocation",
    "origination location":  "originationLocation",
    "warehouse":             "warehouse",
    "ship from":             "warehouse",
    "location":              "warehouse",
    "branch":                "warehouse",
    "aka":                   "aka",
    "also known as":         "aka",
    "enduser zip":           "enduserZip",
    "end user zip":          "enduserZip",
    "destination":           "destinationLocation",
    "destination state":     "destinationLocation",
    "destination state/region": "destinationLocation",
    "gross weight":          "grossWeight",
    "net weight":            "netWeight",
}

# Lines to ignore completely
_SKIP_RE = re.compile(
    r"(?:"
    r"^page\s+\d+\s+of\s+\d+\s*$"
    r"|^purchase\s+order\s*$"
    r"|^invoice\s*$"
    r"|^sales\s+order\s*$"
    r"|this\s+purchase\s+order\s+is\s+subject"
    r"|purchase\s+order\s+number\s+must\s+appear"
    r"|upon\s+receipt\s+of\s+a\s+po"
    r"|supplier(?:'s)?\s+acceptance"
    r"|the\s+po\s+shall"
    r"|if\s+a\s+shipping\s+delay"
    r"|all\s+invoices\s+must\s+be\s+sent"
    r"|for\s+delivery\s+term\s+or"
    r"|routing\s+guide\s+https?"
    r"|visit\s+us\s+at\s+"
    r"|follow\s+us\s+@"
    r"|this\s+transmission\s+is"
    r"|^disclaimer"
    r"|^confidential"
    r"|strictly\s+prohibited"
    r"|if\s+you\s+(?:are\s+not|have\s+received)"
    r"|^copyright"
    r"|^all\s+rights"
    r"|sincerely\s*,?\s*$"
    r"|do\s+not\s+show\s+prices"
    r"|ltl,\s+then\s+call"
    r"|fedex,\s+the\s+account"
    r"|trimark\s+terms\s+of\s+purchase"
    r"|trimarkusa\.com/site"
    r"|pps\d"
    r"|^https?://"
    r")",
    re.IGNORECASE,
)

# Table column header lines (contain only header words, not data)
_COL_HEADER_RE = re.compile(
    r"^(?:"
    r"supplier\s+model\s+number"
    r"|customer\s+name\s*$"
    r"|item\s+name\s*$"
    r"|purch(?:ase)?\s+price"
    r"|line\s+net"
    r"|discnt"
    r"|tmk#"
    r"|u/m\s*$"
    r"|pos\s*$"
    r")$",
    re.IGNORECASE,
)

_CURRENCY_CODE_RE = re.compile(r"^(?:USD|EUR|GBP|CAD|AUD|JPY|CNY)\s*$")


# ─────────────────────────────────────────────────────────────────────────────
#  DATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _norm_date(raw: str) -> str:
    s = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    m = re.fullmatch(r"(\d{1,2})([A-Za-z]{3})(\d{4})", s)
    if m:
        mon = _MONTHS.get(m.group(2).lower())
        if mon:
            return f"{m.group(3)}-{mon}-{m.group(1).zfill(2)}"
    m = re.fullmatch(r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})", s)
    if m:
        yr = m.group(3)
        if len(yr) == 2:
            yr = ("20" + yr) if int(yr) < 50 else ("19" + yr)
        return f"{yr}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"
    m = re.fullmatch(r"([A-Za-z]{3})[\s\-]?(\d{1,2})[\s\-,]?(\d{4})", s)
    if m:
        mon = _MONTHS.get(m.group(1).lower())
        if mon:
            return f"{m.group(3)}-{mon}-{m.group(2).zfill(2)}"
    return s


def _is_date_str(s: str) -> bool:
    return bool(
        re.search(r"\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}", s)
        or re.fullmatch(r"\d{1,2}[A-Za-z]{3}\d{4}", s.strip())
        or re.fullmatch(r"[A-Za-z]{3}[\s\-]?\d{1,2}[\s\-,]?\d{4}", s.strip())
    )


# ─────────────────────────────────────────────────────────────────────────────
#  VALUE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _norm_price(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = re.sub(r"[^\d.]", "", raw.replace(",", ""))
        try:
            return float(cleaned)
        except ValueError:
            pass
    return 0.0


def _norm_phone(raw: str) -> str:
    return re.sub(r"\D", "", raw or "")


# ─────────────────────────────────────────────────────────────────────────────
#  LINE CLASSIFIERS
# ─────────────────────────────────────────────────────────────────────────────
def _is_label(s: str) -> bool:
    return s.strip().lower() in _LABEL_MAP


def _is_skip(s: str) -> bool:
    return bool(_SKIP_RE.search(s))


def _is_col_header(s: str) -> bool:
    return bool(_COL_HEADER_RE.match(s.strip()))


def _is_email_addr(s: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}", s.strip()))


def _is_phone_line(s: str) -> bool:
    digits = re.sub(r"\D", "", s)
    return (
        7 <= len(digits) <= 15
        and bool(re.search(r"[\(\)\-\.\s]", s))
        and not re.search(r"[a-zA-Z]", s)
    )


def _is_country(s: str) -> bool:
    return s.strip().upper() in {
        "UNITED STATES", "UNITED STATES OF AMERICA",
        "USA", "US", "CANADA", "UNITED KINGDOM", "UK", "AUSTRALIA",
    }


def _is_street(s: str) -> bool:
    return bool(re.search(
        r"\b\d+\b.{0,60}\b(?:st|street|ave|avenue|blvd|boulevard|rd|road|"
        r"dr|drive|ln|lane|ct|court|pkwy|parkway|way|hwy|highway|"
        r"ste|suite|fl|floor|plaza|place|pl|ctr|center|town\s+ctr|"
        r"circle|cir|box|po\s+box|valley)\b",
        s, re.IGNORECASE,
    ))


def _parse_csz(s: str) -> dict | None:
    """Parse City State ZIP lines (with or without comma separator)."""
    # With comma: "Chicago, IL 60695"
    m = re.match(
        r"^(.+?),\s*([A-Z]{2})\s+(\d{5}(?:-\d{4})?)"
        r"(?:\s+(?:United\s+States?|USA?))?\s*$",
        s.strip(), re.IGNORECASE,
    )
    if m and m.group(2).upper() in _STATES:
        return {"city": m.group(1).strip(),
                "state": m.group(2).upper(), "zip": m.group(3)}
    # Without comma: "LEWISVILLE TX 75067"
    m = re.match(
        r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)"
        r"(?:\s+(?:United\s+States?|USA?))?\s*$",
        s.strip(), re.IGNORECASE,
    )
    if m and m.group(2).upper() in _STATES:
        return {"city": m.group(1).strip(),
                "state": m.group(2).upper(), "zip": m.group(3)}
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  ADDRESS BLOCK CONSUMER
# ─────────────────────────────────────────────────────────────────────────────
def _empty_addr() -> dict:
    return {"name": "", "address1": "", "address2": "",
            "city": "", "state": "", "zip": "", "country": ""}


def _consume_address(lines: list[str], start: int) -> tuple[dict, int]:
    """Read lines for one address block. Returns (addr, next_idx)."""
    addr = _empty_addr()
    i = start
    while i < len(lines):
        s = lines[i].strip()
        i += 1

        if not s:
            continue

        # Stop: new label section or boilerplate
        if _is_skip(s) or _is_col_header(s):
            i -= 1
            break
        if re.match(
            r"^(?:ship\s+to|bill\s+to|payment\s+terms?|freight\s+terms?|"
            r"delivery\s+terms?|contact\s+name|contact\s*#)\s*:?\s*$",
            s, re.IGNORECASE,
        ):
            i -= 1
            break
        if (_is_label(s)
                and s.strip().lower() not in ("contact", "contact name",
                                               "contact #", "contact#")):
            i -= 1
            break

        if _is_email_addr(s) or _is_phone_line(s):
            continue
        if _is_country(s):
            addr["country"] = s.strip().title()
            continue

        csz = _parse_csz(s)
        if csz:
            addr.update(csz)
            continue

        if _is_street(s):
            if not addr["address1"]:
                addr["address1"] = s
            elif not addr["address2"]:
                addr["address2"] = s
            continue

        # Name / overflow lines
        if not addr["name"]:
            addr["name"] = s
        elif not addr["address1"]:
            addr["address1"] = s
        elif not addr["address2"]:
            addr["address2"] = s

    return addr, i


# ─────────────────────────────────────────────────────────────────────────────
#  EMAIL HEADER PARSER
# ─────────────────────────────────────────────────────────────────────────────
def _parse_email_headers(lines: list[str], data: dict) -> None:
    for line in lines:
        s = line.strip()

        m = re.match(r'^From:\s+"?([^"<]+)"?\s*<([^>]+)>', s, re.IGNORECASE)
        if m:
            data.setdefault("_sender_name",  m.group(1).strip().strip('"'))
            data.setdefault("_sender_email", m.group(2).strip())
            continue

        m = re.match(r"^Sent:\s+(.+)$", s, re.IGNORECASE)
        if m and not data.get("_sent_date"):
            date_part = m.group(1).strip().split()[0]
            data["_sent_date"] = date_part
            continue

        m = re.match(r"^Subject:\s+(.+)$", s, re.IGNORECASE)
        if m:
            subj = m.group(1)
            po_m = re.search(
                r"(?:PO\s+[Nn]o\.?|P/?O\s+(?:[Nn]o\.?|#|[Nn]umber)?|"
                r"Purchase\s+Order\s+(?:[Nn]o\.?|#))\s*[:\-]?\s*([A-Z0-9][\w\-]{2,25})",
                subj, re.IGNORECASE,
            )
            if po_m:
                data.setdefault("_subject_po", po_m.group(1).strip())
            mf_m = re.search(r"\bM/?F\s+(.+)", subj, re.IGNORECASE)
            if mf_m:
                data.setdefault("markFor", mf_m.group(1).strip())


# ─────────────────────────────────────────────────────────────────────────────
#  FIELD SETTER  (never overwrites; handles date normalisation)
# ─────────────────────────────────────────────────────────────────────────────
def _set(data: dict, field: str, value: str) -> None:
    if data.get(field):
        return
    if field in _DATE_FIELDS:
        if _is_date_str(value):
            data[field] = _norm_date(value)
        # Don't store non-date values in date fields
        return
    data[field] = value


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN BLOCK / INLINE PARSER
# ─────────────────────────────────────────────────────────────────────────────
def _parse_blocks(lines: list[str], data: dict) -> None:
    label_queue: list[str] = []
    i = 0

    while i < len(lines):
        s = lines[i].strip()
        i += 1

        # Blank line: flush label queue
        if not s:
            label_queue.clear()
            continue

        # Skip boilerplate / column headers
        if _is_skip(s) or _is_col_header(s):
            label_queue.clear()
            continue

        # "Order total" — next value may be currency code, then price.
        # Remove from label queue logic; handled in fallback.
        if re.match(r"^order\s+total\s*$", s, re.IGNORECASE):
            label_queue.clear()
            continue

        # ── Section triggers ──────────────────────────────────────────────────
        # "Ship To:"
        ship_m = re.match(r"^ship\s+to\s*:?\s*(.*)$", s, re.IGNORECASE)
        if ship_m:
            label_queue.clear()
            data.setdefault("shipToAddress", _empty_addr())
            inline = ship_m.group(1).strip()
            if inline and not data["shipToAddress"]["name"]:
                data["shipToAddress"]["name"] = inline
            addr, i = _consume_address(lines, i)
            for k, v in addr.items():
                if v and not data["shipToAddress"].get(k):
                    data["shipToAddress"][k] = v
            continue

        # "Bill To:"
        bill_m = re.match(r"^bill\s+to\s*:?\s*(.*)$", s, re.IGNORECASE)
        if bill_m:
            label_queue.clear()
            data.setdefault("billingAddress", _empty_addr())
            inline = bill_m.group(1).strip()
            if inline and not data["billingAddress"]["name"]:
                data["billingAddress"]["name"] = inline
            addr, i = _consume_address(lines, i)
            for k, v in addr.items():
                if v and not data["billingAddress"].get(k):
                    data["billingAddress"][k] = v
            continue

        # "Supplier Address"
        if re.match(r"^supplier\s+address\s*:?\s*$", s, re.IGNORECASE):
            label_queue.clear()
            addr, i = _consume_address(lines, i)
            data.setdefault("_supplierAddress", addr)
            continue

        # ── Space-separated special patterns ──────────────────────────────────
        # "Origin State   FL"
        m = re.match(r"^origin\s+state\s+([A-Z]{2})\s*$", s, re.IGNORECASE)
        if m:
            if not data.get("originationLocation"):
                data["originationLocation"] = m.group(1).upper()
            label_queue.clear()
            continue

        # "Destination State/Region   VA/REGION05"
        m = re.match(r"^destination\s+state(?:/region)?\s+(.+)$", s, re.IGNORECASE)
        if m:
            if not data.get("destinationLocation"):
                data["destinationLocation"] = m.group(1).strip()
            label_queue.clear()
            continue

        # "Concept =VALUE"
        m = re.match(r"^concept\s*[=:]\s*(.+)$", s, re.IGNORECASE)
        if m:
            data.setdefault("_item_concept", m.group(1).strip())
            label_queue.clear()
            continue

        # "Description = VALUE"
        m = re.match(r"^description\s*[=:]\s*(.+)$", s, re.IGNORECASE)
        if m:
            data.setdefault("_item_description", m.group(1).strip())
            label_queue.clear()
            continue

        # "MS: VALUE"
        m = re.match(r"^(?:MS|Market\s+Segment)\s*[:/]\s*(.+)$", s, re.IGNORECASE)
        if m:
            if not data.get("marketSegment"):
                data["marketSegment"] = m.group(1).strip()
            label_queue.clear()
            continue

        # ── Known label: push to queue ────────────────────────────────────────
        if _is_label(s):
            field = _LABEL_MAP[s.lower()]
            label_queue.append(field)
            continue

        # ── Inline "Label: Value" ─────────────────────────────────────────────
        m = re.match(r"^(.{2,50}?)\s*:\s*(.+)$", s)
        if m:
            lk  = m.group(1).strip().lower()
            val = m.group(2).strip()
            if val and lk in _LABEL_MAP:
                _set(data, _LABEL_MAP[lk], val)
                label_queue.clear()
                continue

        # ── Value line: assign to front of queue ──────────────────────────────
        if label_queue:
            field = label_queue.pop(0)
            # Skip currency codes when field is a price — price follows next line
            if field == "overallPrice" and _CURRENCY_CODE_RE.match(s):
                label_queue.insert(0, field)
                continue
            _set(data, field, s)
            continue

        # ── Standalone email / phone ──────────────────────────────────────────
        if _is_email_addr(s) and not data.get("email"):
            data["email"] = s
            continue
        if _is_phone_line(s) and not data.get("phoneNumber"):
            data["phoneNumber"] = _norm_phone(s)
            continue


# ─────────────────────────────────────────────────────────────────────────────
#  FALLBACK REGEX SWEEPS
# ─────────────────────────────────────────────────────────────────────────────
def _fallback(text: str, data: dict) -> None:

    # PO number
    if not data.get("po"):
        for pat in [
            r"(?:PO\s+[Nn]o\.?|P/?O\s+(?:[Nn]o\.?|#|[Nn]umber)?|"
            r"Purchase\s+Order\s+[Nn]o\.?)\s*[:\-]?\s*([A-Z0-9][\w\-]{2,25})",
            r"Order\s+[Nn]o\.?\s*[:\-]?\s*([A-Z0-9][\w\-]{2,25})",
        ]:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                data["po"] = m.group(1).strip()
                break
    if not data.get("po") and data.get("_subject_po"):
        data["po"] = data["_subject_po"]

    # Buyer / email from sender
    if not data.get("buyerName") and data.get("_sender_name"):
        data["buyerName"] = data["_sender_name"]
    if not data.get("email") and data.get("_sender_email"):
        data["email"] = data["_sender_email"]

    # Order date from Sent header
    if not data.get("orderDate") and data.get("_sent_date"):
        data["orderDate"] = _norm_date(data["_sent_date"])

    # customerName: prefer shipToAddress name; reject obvious table-header garbage
    _table_junk = {"name", "customer name", "customer", "ship to", "bill to"}
    if not data.get("customerName") or data["customerName"].lower() in _table_junk:
        data["customerName"] = ""   # clear junk value
        sn = data.get("shipToAddress", {}).get("name", "")
        if sn and sn.lower() not in _table_junk:
            data["customerName"] = sn

    # storeNumber from customerName "#NNNN"
    if not data.get("storeNumber") and data.get("customerName"):
        m = re.search(r"#(\w+)", data["customerName"])
        if m:
            data["storeNumber"] = m.group(1)

    # aka = customerName without trailing #store
    if not data.get("aka") and data.get("customerName"):
        aka = re.sub(r"\s*#\w+\s*$", "", data["customerName"]).strip()
        if aka and aka != data["customerName"]:
            data["aka"] = aka

    # enduserZip from shipToAddress
    if not data.get("enduserZip"):
        z = data.get("shipToAddress", {}).get("zip", "")
        if z:
            data["enduserZip"] = z

    # originationLocation
    if not data.get("originationLocation"):
        m = re.search(r"Origin\s+State\s+([A-Z]{2})", text, re.IGNORECASE)
        if m:
            data["originationLocation"] = m.group(1).upper()

    # marketSegment
    if not data.get("marketSegment"):
        m = re.search(
            r"^(?:MS|Market\s+Segment)\s*[:/]\s*(.+)$",
            text, re.IGNORECASE | re.MULTILINE,
        )
        if m:
            data["marketSegment"] = m.group(1).strip()

    # freightTerms — prefer short clean value (e.g. "Collect") over long delivery terms
    # First try "Freight terms\nCollect" pattern (short, definitive)
    ft_short = re.search(
        r"Freight\s+terms?\s*\n\s*(Collect|Prepaid|Third\s+Party|Prepaid\s*&\s*Add)\s*(?:\n|$)",
        text, re.IGNORECASE,
    )
    if ft_short:
        data["freightTerms"] = ft_short.group(1).strip()
    elif not data.get("freightTerms"):
        m = re.search(
            r"(?:Freight\s+terms?|Delivery\s+terms?)\s*[:\n]\s*(.{3,80}?)(?:\n|$)",
            text, re.IGNORECASE,
        )
        if m:
            data["freightTerms"] = m.group(1).strip()

    # overallPrice — handles "Order total\nUSD\n1,143.50" and "Gross amount\n1,143.50"
    if not data.get("overallPrice"):
        for pat in [
            r"(?:Gross\s+amount|Grand\s+total|Invoice\s+total|Total\s+amount)"
            r"\s*\n\s*([\d,]+\.\d{2})",
            r"(?:Order\s+total)\s*\n\s*(?:USD|EUR|GBP|CAD)?\s*\n?\s*([\d,]+\.\d{2})",
            r"(?:Gross\s+amount)\s+([\d,]+\.\d{2})",
        ]:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                data["overallPrice"] = _norm_price(m.group(1))
                break

    # desiredShipDate
    if not data.get("desiredShipDate"):
        m = re.search(
            r"(?:Delivery\s+date|Required\s+by|Need\s+date|Due\s+date)"
            r"[\s:]+(\d{1,2}[A-Za-z]{3}\d{4}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",
            text, re.IGNORECASE,
        )
        if m:
            data["desiredShipDate"] = _norm_date(m.group(1))

    # scheduleShipDate
    if not data.get("scheduleShipDate"):
        m = re.search(
            r"(?:Ship\s+by|Scheduled\s+ship(?:\s+date)?|Ship\s+date)"
            r"[\s:]+(\d{1,2}[A-Za-z]{3}\d{4}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",
            text, re.IGNORECASE,
        )
        if m:
            data["scheduleShipDate"] = _norm_date(m.group(1))

    # Phone
    if not data.get("phoneNumber"):
        m = re.search(
            r"(?:Tel|Phone|Ph|Contact\s*#)\s*[:\s]+(\(?\d{3}\)?[\s\-\.]\d{3}[\s\-\.]\d{4})",
            text, re.IGNORECASE,
        )
        if m:
            data["phoneNumber"] = _norm_phone(m.group(1))

    # workgroup
    if not data.get("workgroup"):
        m = re.search(
            r"(?:Workgroup|Work\s+Group|Department|Dept)\s*[:\n]\s*(.{2,60}?)(?:\n|$)",
            text, re.IGNORECASE,
        )
        if m:
            data["workgroup"] = m.group(1).strip()


# ─────────────────────────────────────────────────────────────────────────────
#  ITEM TABLE EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
_TOTAL_SKIP = re.compile(
    r"\b(?:sub[\s\-]?total|grand\s+total|order\s+total|invoice\s+total|"
    r"amount\s+due|balance\s+due|tax|freight|handling|discount|total)\b",
    re.IGNORECASE,
)


def _make_item(item="", qty=1, unit_price=0.0, model="", concept="",
               family="", request_date="", price_date="",
               delivery_services="", features="") -> dict:
    return {
        "item":             item,
        "qty":              qty,
        "unitPrice":        round(float(unit_price), 2),
        "requestDate":      request_date,
        "priceDate":        price_date,
        "concept":          concept,
        "family":           family,
        "model":            model,
        "deliveryServices": delivery_services,
        "features":         features,
    }


def _extract_items(text: str, extra: dict) -> list[dict]:
    items: list[dict] = []

    # ── Strategy 1: TriMark-style multi-column row ────────────────────────────
    # "1  GRAL-72D3  BONEFISH GRILL #0706  FOOD WARMER...  1  EA  10003578  1,143.50  EA  0.00  09Feb2026  1,143.50"
    trimark_re = re.compile(
        r"^(\d{1,3})\s+"
        r"([A-Z0-9][\w\-\.]{2,25})\s+"
        r"(.+?)\s{2,}"
        r"(.+?)\s{2,}"
        r"(\d{1,5})\s+"
        r"(?:[A-Z]{2,3}\s+)?"
        r"(?:\w{4,15}\s+)?"
        r"([\d,]+\.\d{2})\s+"
        r"(?:[A-Z]{2,3}\s+)?"
        r"([\d,]+\.\d{2})\s+"
        r"(\d{1,2}[A-Za-z]{3}\d{4}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\s+"
        r"([\d,]+\.\d{2})",
        re.MULTILINE,
    )
    for m in trimark_re.finditer(text):
        model     = m.group(2).strip()
        item_name = m.group(4).strip()
        qty       = int(m.group(5))
        price     = _norm_price(m.group(6))
        del_date  = _norm_date(m.group(8))

        after = text[m.end():m.end() + 400]
        concept = ""
        con_m = re.search(r"Concept\s*[=:]\s*([^\n]+)", after, re.IGNORECASE)
        if con_m:
            concept = con_m.group(1).strip()
        elif extra.get("_item_concept"):
            concept = extra["_item_concept"]

        family = ""
        desc_m = re.search(r"Description\s*[=:]\s*([^\n]+)", after, re.IGNORECASE)
        if desc_m:
            family = desc_m.group(1).strip()
        elif extra.get("_item_description"):
            family = extra["_item_description"]

        items.append(_make_item(
            item=item_name,
            qty=qty,
            unit_price=price,
            model=model,
            concept=concept,
            family=family,
            request_date=del_date,
        ))

    if items:
        return items

    # ── Strategy 2: "Item:XX - Description:YY" detail block ──────────────────
    detail_re = re.compile(
        r"Item\s*:\s*([^\-\n]+?)\s*-\s*Description\s*:\s*([^\n]+)",
        re.IGNORECASE,
    )
    for m in detail_re.finditer(text):
        item_id  = m.group(1).strip()
        features = m.group(2).strip()
        # Find model number on the line immediately before this match
        lines_before = text[:m.start()].rstrip().splitlines()
        model = ""
        for lb in reversed(lines_before):
            lb = lb.strip()
            if lb and not _is_skip(lb) and not _is_col_header(lb):
                model = lb
                break
        # Find price in a 600-char window AFTER this block (e.g. "Order total ... 1,143.50")
        window_after = text[m.end():m.end() + 600]
        price = 0.0
        p_m = re.search(r"([\d,]+\.\d{2})", window_after)
        if p_m:
            price = _norm_price(p_m.group(1))
        items.append(_make_item(
            item=item_id,
            model=model,
            unit_price=price,
            features=features,
            concept=extra.get("_item_concept", ""),
            family=extra.get("_item_description", ""),
        ))

    if items:
        return items

    # ── Strategy 3: Two-price row (desc  qty  $unit  $ext) ───────────────────
    two_re = re.compile(
        r"^(?!.*(?:" + _TOTAL_SKIP.pattern + r"))"
        r"(.{3,60}?)\s{2,}(\d{1,5}(?:\.\d+)?)"
        r"\s+\$?\s*([\d,]+\.\d{1,2})\s+\$?\s*([\d,]+\.\d{1,2})\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    for m in two_re.finditer(text):
        desc = m.group(1).strip()
        if len(desc) < 3 or _TOTAL_SKIP.search(desc):
            continue
        try:
            items.append(_make_item(item=desc, qty=int(float(m.group(2))),
                                    unit_price=_norm_price(m.group(3))))
        except Exception:
            pass
    if items:
        return items

    # ── Strategy 4: Table header → data rows ─────────────────────────────────
    hdr = re.search(
        r"(?:Desc(?:ription)?|Product|Item|Model|Part)"
        r".{0,100}?(?:Qty|Quantity|QTY)"
        r".{0,100}?(?:Unit\s+Price|Price|Rate|Each)",
        text, re.IGNORECASE | re.DOTALL,
    )
    if hdr:
        row_re = re.compile(
            r"^(.{3,60}?)\s+(\d{1,5})\s+\$?\s*([\d,]+\.?\d{0,2})\s*$",
            re.MULTILINE,
        )
        for m in row_re.finditer(text[hdr.end():]):
            desc = m.group(1).strip()
            if _TOTAL_SKIP.search(desc) or len(desc) < 3:
                continue
            try:
                items.append(_make_item(item=desc, qty=int(m.group(2)),
                                        unit_price=_norm_price(m.group(3))))
            except Exception:
                pass
        if items:
            return items

    # ── Strategy 5: Numbered rows ────────────────────────────────────────────
    num_re = re.compile(
        r"^\s*\d{1,3}[\.\)]\s+(.{3,60}?)\s+(\d{1,5})\s+\$?([\d,]+\.\d{2})\s*$",
        re.MULTILINE,
    )
    for m in num_re.finditer(text):
        desc = m.group(1).strip()
        if _TOTAL_SKIP.search(desc):
            continue
        try:
            items.append(_make_item(item=desc, qty=int(m.group(2)),
                                    unit_price=_norm_price(m.group(3))))
        except Exception:
            pass
    if items:
        return items

    # ── Strategy 6: Generic "desc  qty  price" ───────────────────────────────
    any_re = re.compile(
        r"^(?!\s*(?:Total|Sub.?total|Tax|Discount|Shipping|Freight|Balance))"
        r"(.{3,60}?)\s+(\d{1,5})\s+\$?([\d,]+\.\d{2})\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    for m in any_re.finditer(text):
        desc = m.group(1).strip()
        if _TOTAL_SKIP.search(desc) or len(desc) < 3:
            continue
        try:
            items.append(_make_item(item=desc, qty=int(m.group(2)),
                                    unit_price=_norm_price(m.group(3))))
        except Exception:
            pass

    return items


# ─────────────────────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate(result: dict) -> dict[str, list[str]]:
    errors, warnings = [], []
    if not result.get("po"):
        errors.append("PO / Order number is missing.")
    for df in ("scheduleShipDate", "desiredShipDate"):
        v = result.get(df, "")
        if v and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            errors.append(f"{df} bad format: {v!r}")
    for f in ("customerName", "buyerName", "freightTerms"):
        if not result.get(f):
            warnings.append(f"{f} not found.")
    if result.get("overallPrice", 0.0) == 0.0:
        warnings.append("overallPrice is zero or not found.")
    if not result.get("items"):
        warnings.append("No line items found.")
    if not result.get("shipToAddress", {}).get("zip"):
        warnings.append("Ship-to ZIP not found.")
    return {"errors": errors, "warnings": warnings}


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def extract_po_data(ocr_text: str) -> dict[str, Any]:
    """
    Extract structured PO data from Surya OCR text.
    Handles label-block and inline-colon Surya OCR layouts.
    """
    if not ocr_text or not ocr_text.strip():
        return {"error": "Empty OCR text."}

    log.info("extract_po_data: %d chars", len(ocr_text))

    text_raw = re.sub(r"\r\n|\r", "\n", ocr_text)
    text_raw = re.sub(r"---\s*PAGE BREAK\s*---", "\n\n", text_raw, flags=re.IGNORECASE)
    lines = [l.rstrip() for l in text_raw.splitlines()]

    data: dict[str, Any] = {}

    # Phase 1: email envelope headers
    _parse_email_headers(lines, data)

    # Phase 2: main block / inline parser
    _parse_blocks(lines, data)

    # Phase 3: fallback regex sweeps
    _fallback(text_raw, data)

    # Phase 4: line item extraction
    items = _extract_items(text_raw, data)

    # Phase 5: last-resort price
    if not data.get("overallPrice"):
        amounts = re.findall(r"\$?\s*([\d,]+\.\d{2})", text_raw)
        if amounts:
            data["overallPrice"] = _norm_price(amounts[-1])

    # Normalise types
    for df in _DATE_FIELDS:
        v = data.get(df, "")
        if v and isinstance(v, str):
            data[df] = _norm_date(v)

    data["overallPrice"]    = _norm_price(data.get("overallPrice", 0))
    data["oneTimeDiscount"] = _norm_price(data.get("oneTimeDiscount", 0))
    if data.get("phoneNumber"):
        data["phoneNumber"] = _norm_phone(data["phoneNumber"])

    ea   = _empty_addr()
    ship = {**ea, **data.get("shipToAddress", {})}
    bill = {**ea, **data.get("billingAddress", {})}

    result: dict[str, Any] = {
        # ── REQUIRED HEADER FIELDS ──────────────────────────────────────────
        "po":                  data.get("po", ""),
        "customerName":        data.get("customerName", ""),
        "phoneNumber":         data.get("phoneNumber", ""),
        "buyerName":           data.get("buyerName", ""),
        "aka":                 data.get("aka", ""),
        "storeNumber":         data.get("storeNumber", ""),
        "originationLocation": data.get("originationLocation", ""),
        "enduserZip":          data.get("enduserZip", ""),
        "workgroup":           data.get("workgroup", ""),
        "freightTerms":        data.get("freightTerms", ""),
        "scheduleShipDate":    data.get("scheduleShipDate", ""),
        "desiredShipDate":     data.get("desiredShipDate", ""),
        "marketSegment":       data.get("marketSegment", ""),
        "overallPrice":        data.get("overallPrice", 0.0),
        "oneTimeDiscount":     data.get("oneTimeDiscount", 0.0),
        # ── ADDRESSES ───────────────────────────────────────────────────────
        "billingAddress":      bill,
        "shipToAddress":       ship,
        # ── LINE ITEMS ──────────────────────────────────────────────────────
        "items":               items,
        # ── EXTRA ───────────────────────────────────────────────────────────
        "supplierNo":          data.get("supplierNo", ""),
        "customerNo":          data.get("customerNo", ""),
        "email":               data.get("email", ""),
        "orderDate":           data.get("orderDate", ""),
        "printDate":           data.get("printDate", ""),
        "paymentTerms":        data.get("paymentTerms", ""),
        "deliveryMethod":      data.get("deliveryMethod", ""),
        "currency":            data.get("currency", ""),
        "markFor":             data.get("markFor", ""),
        "grossWeight":         data.get("grossWeight", ""),
        "destinationLocation": data.get("destinationLocation", ""),
        "warehouse":           data.get("warehouse", ""),
    }

    result["_validation"] = validate(result)
    log.info(
        "Done: po=%r customer=%r buyer=%r items=%d total=%.2f err=%d warn=%d",
        result["po"], result["customerName"], result["buyerName"],
        len(items), result["overallPrice"],
        len(result["_validation"]["errors"]),
        len(result["_validation"]["warnings"]),
    )
    return result