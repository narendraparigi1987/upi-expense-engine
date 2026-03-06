"""
PDF bank statement parser.
Supports two modes:
  1. Text-based PDF  → pdfplumber direct extraction
  2. Scanned PDF     → pdf2image + pytesseract OCR
"""

import re
import io
from datetime import datetime
from typing import Optional
import pdfplumber
from .models import Transaction


# ─── Date patterns found in Indian bank statements ───────────────────────────
DATE_PATTERNS = [
    r"\d{2}/\d{2}/\d{4}",   # 01/03/2024
    r"\d{2}-\d{2}-\d{4}",   # 01-03-2024
    r"\d{2} \w{3} \d{4}",   # 01 Mar 2024
    r"\d{2}/\d{2}/\d{2}",   # 01/03/24
]

AMOUNT_PATTERN = re.compile(r"[\d,]+\.\d{2}")

UPI_ID_PATTERN = re.compile(
    r"[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}",
    re.IGNORECASE,
)


def _parse_date(raw: str) -> Optional[datetime]:
    formats = ["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d/%m/%y"]
    for fmt in formats:
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    return None


def _parse_amount(raw: str) -> float:
    return float(raw.replace(",", ""))


def _extract_upi_id(text: str) -> Optional[str]:
    m = UPI_ID_PATTERN.search(text)
    return m.group(0) if m else None


def _classify_row_type(row_text: str, amount: float) -> str:
    """Heuristic: look for debit/credit keywords or negative amounts."""
    lower = row_text.lower()
    if any(k in lower for k in ["dr", "debit", "withdrawal", "paid", "purchase"]):
        return "debit"
    if any(k in lower for k in ["cr", "credit", "deposit", "received", "refund"]):
        return "credit"
    # fallback: positive = credit, negative = debit (some formats use signed amounts)
    return "credit" if amount >= 0 else "debit"


# ─── Main parser ─────────────────────────────────────────────────────────────

class PDFParser:
    """
    Parses Indian bank statement PDFs.
    Handles HDFC, SBI, ICICI, Axis, Kotak common formats.
    Falls back to OCR for scanned statements.
    """

    def parse(self, file_bytes: bytes) -> list[Transaction]:
        transactions = self._try_text_extraction(file_bytes)
        if len(transactions) < 3:
            # Too few transactions found via text; try OCR
            transactions = self._try_ocr_extraction(file_bytes)
        return transactions

    # ─── Text-based extraction ────────────────────────────────────────────

    def _try_text_extraction(self, file_bytes: bytes) -> list[Transaction]:
        transactions: list[Transaction] = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        txns = self._parse_table(table)
                        transactions.extend(txns)
                else:
                    # No table detected; try line-by-line parsing
                    text = page.extract_text() or ""
                    txns = self._parse_lines(text.splitlines())
                    transactions.extend(txns)
        return transactions

    def _parse_table(self, table: list[list]) -> list[Transaction]:
        """
        Detect header row then map columns to fields.
        Handles variable column orders across banks.
        """
        if not table or len(table) < 2:
            return []

        header = [str(c).lower().strip() if c else "" for c in table[0]]
        col = self._map_columns(header)
        if col is None:
            return []

        transactions = []
        for row in table[1:]:
            if not row or all(c in (None, "") for c in row):
                continue
            try:
                txn = self._row_to_transaction(row, col)
                if txn:
                    transactions.append(txn)
            except Exception:
                continue
        return transactions

    def _map_columns(self, header: list[str]) -> Optional[dict]:
        """Map header names to column indices."""
        col: dict = {}
        for i, h in enumerate(header):
            if any(k in h for k in ["date", "txn date", "value date", "trans date"]):
                col.setdefault("date", i)
            if any(k in h for k in ["narration", "description", "particulars", "remarks", "details"]):
                col.setdefault("description", i)
            if any(k in h for k in ["debit", "withdrawal", "dr"]):
                col.setdefault("debit", i)
            if any(k in h for k in ["credit", "deposit", "cr"]):
                col.setdefault("credit", i)
            if any(k in h for k in ["amount"]):
                col.setdefault("amount", i)
            if any(k in h for k in ["balance", "bal"]):
                col.setdefault("balance", i)
            if any(k in h for k in ["ref", "chq", "reference", "utr"]):
                col.setdefault("reference", i)

        if "date" not in col or "description" not in col:
            return None
        if "debit" not in col and "credit" not in col and "amount" not in col:
            return None
        return col

    def _row_to_transaction(self, row: list, col: dict) -> Optional[Transaction]:
        def cell(key: str) -> str:
            idx = col.get(key)
            if idx is None or idx >= len(row):
                return ""
            return str(row[idx] or "").strip()

        date_str = cell("date")
        date = _parse_date(date_str)
        if not date:
            return None

        description = cell("description")
        if not description:
            return None

        # Resolve amount and type
        debit_str = cell("debit")
        credit_str = cell("credit")
        amount_str = cell("amount")

        debit_val = _parse_amount(debit_str) if debit_str else 0.0
        credit_val = _parse_amount(credit_str) if credit_str else 0.0

        if debit_val > 0:
            amount, txn_type = debit_val, "debit"
        elif credit_val > 0:
            amount, txn_type = credit_val, "credit"
        elif amount_str:
            amount = _parse_amount(amount_str)
            txn_type = _classify_row_type(description, amount)
        else:
            return None

        balance_str = cell("balance")
        balance = _parse_amount(balance_str) if balance_str else None

        return Transaction(
            date=date,
            description=description,
            amount=abs(amount),
            transaction_type=txn_type,
            balance=balance,
            upi_id=_extract_upi_id(description),
            reference=cell("reference") or None,
            raw="|".join(str(c or "") for c in row),
        )

    def _parse_lines(self, lines: list[str]) -> list[Transaction]:
        """Fallback: regex scan lines for date + amount patterns."""
        date_re = re.compile("|".join(DATE_PATTERNS))
        transactions = []
        for line in lines:
            dates = date_re.findall(line)
            amounts = AMOUNT_PATTERN.findall(line)
            if not dates or not amounts:
                continue
            date = _parse_date(dates[0])
            if not date:
                continue
            amount = _parse_amount(amounts[0])
            txn_type = _classify_row_type(line, amount)
            transactions.append(
                Transaction(
                    date=date,
                    description=line.strip(),
                    amount=abs(amount),
                    transaction_type=txn_type,
                    upi_id=_extract_upi_id(line),
                    raw=line,
                )
            )
        return transactions

    # ─── OCR extraction ───────────────────────────────────────────────────

    def _try_ocr_extraction(self, file_bytes: bytes) -> list[Transaction]:
        try:
            from pdf2image import convert_from_bytes
            import pytesseract
        except ImportError:
            return []

        images = convert_from_bytes(file_bytes, dpi=300)
        all_lines = []
        for img in images:
            text = pytesseract.image_to_string(img, config="--psm 6")
            all_lines.extend(text.splitlines())

        return self._parse_lines(all_lines)
