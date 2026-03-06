"""
CSV/Excel bank statement parser.
Auto-detects column layout from common Indian bank export formats.
"""

import io
import re
from datetime import datetime
from typing import Optional
import pandas as pd
from .models import Transaction
from .pdf_parser import _parse_date, _parse_amount, _extract_upi_id, _classify_row_type

# Matches YYYY-MM-DD or YYYY/MM/DD (ISO-style dates should NOT use dayfirst)
_ISO_DATE_RE = re.compile(r"^\d{4}[-/]\d{2}[-/]\d{2}")


class CSVParser:
    """
    Parses CSV and XLSX bank exports.
    Auto-detects: HDFC, SBI, ICICI, Axis, Kotak, Paytm, PhonePe, GPay formats.
    """

    def parse(self, file_bytes: bytes, filename: str = "") -> list[Transaction]:
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "csv"
        try:
            if ext in ("xlsx", "xls"):
                df = pd.read_excel(io.BytesIO(file_bytes))
            else:
                df = self._read_csv_smart(file_bytes)
        except Exception as e:
            raise ValueError(f"Could not parse file: {e}")

        df = self._normalize_columns(df)
        return self._df_to_transactions(df)

    # Header keywords that strongly indicate a valid transaction table row
    _HEADER_KEYS = [
        "date", "txn", "trans", "narration", "description", "particulars",
        "debit", "credit", "withdrawal", "deposit", "amount", "balance",
        "sl", "sr", "no.",
    ]

    def _read_csv_smart(self, file_bytes: bytes) -> pd.DataFrame:
        """
        Try multiple encodings and skiprow offsets.
        Accepts the first frame whose column headers contain known banking keywords.
        Looks up to 15 rows deep to handle cooperative/rural bank exports that
        include multi-line account summaries before the data table.
        """
        for encoding in ("utf-8", "latin-1", "cp1252", "utf-8-sig"):
            for skip in range(16):
                try:
                    df = pd.read_csv(
                        io.BytesIO(file_bytes),
                        encoding=encoding,
                        skiprows=skip,
                        on_bad_lines="skip",
                    )
                    if len(df.columns) < 3 or len(df) == 0:
                        continue
                    cols_lower = [str(c).lower() for c in df.columns]
                    if any(
                        any(k in c for k in self._HEADER_KEYS)
                        for c in cols_lower
                    ):
                        return df
                except Exception:
                    continue
        return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8", on_bad_lines="skip")

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename columns to canonical names.
        Canonical set: date, description, debit, credit, amount, direction, balance, reference
        """
        col_map = {}
        seen: set[str] = set()  # prevent mapping two columns to the same canonical name

        def map_col(col: str, canonical: str):
            if canonical not in seen:
                col_map[col] = canonical
                seen.add(canonical)

        for col in df.columns:
            lower = str(col).lower().strip()

            # ── Date ──────────────────────────────────────────────────────────
            if any(k in lower for k in [
                "value date", "txn date", "trans date", "transaction date",
                "tran date", "posting date", "posted date", "post date",
                "entry date", "book date", "effective date",
                "sl.no.", "serial",  # some formats put date in first col after serial
                "date",
            ]) and "balance" not in lower:
                map_col(col, "date")

            # ── Description ───────────────────────────────────────────────────
            elif any(k in lower for k in [
                "narration", "description", "particulars", "remarks",
                "details", "txn remarks", "transaction remarks",
                "trans particulars", "transaction particulars",
                "beneficiary", "payee", "sender", "name",
                "memo", "note", "transaction details",
                "raw_description",  # combined_6mo format
            ]):
                map_col(col, "description")

            # ── Explicit debit column ─────────────────────────────────────────
            elif any(k in lower for k in [
                "withdrawal amt", "withdrawal amount", "withdrawal",
                "debit amount", "debit amt", "dr amount", "dr amt",
                "paid out", "amount debited",
                "debit",  # must come after more specific matches
            ]):
                map_col(col, "debit")

            # ── Explicit credit column ────────────────────────────────────────
            elif any(k in lower for k in [
                "deposit amt", "deposit amount", "deposit",
                "credit amount", "credit amt", "cr amount", "cr amt",
                "paid in", "amount credited", "received",
                "credit",  # must come after more specific matches
            ]):
                map_col(col, "credit")

            # ── Single amount column ──────────────────────────────────────────
            elif any(k == lower for k in (
                "amount", "value", "transaction amount", "txn amount",
                "tran amount", "amt",
            )):
                map_col(col, "amount")

            # ── Direction flag (DR/CR or debit/credit text) ───────────────────
            elif any(k == lower for k in (
                "dr/cr", "cr/dr", "type", "txn type", "tran type",
                "transaction type", "direction", "indicator",
                "debit/credit", "cr dr",
            )):
                map_col(col, "direction")

            # ── Balance ───────────────────────────────────────────────────────
            elif any(k in lower for k in [
                "closing balance", "available balance", "running balance",
                "balance after", "net balance", "balance",
                "bal", "avl bal", "avail bal",
            ]):
                map_col(col, "balance")

            # ── Reference ─────────────────────────────────────────────────────
            elif any(k in lower for k in [
                "ref no", "ref number", "chq no", "cheque no",
                "utr", "utr no", "utr number", "reference no",
                "transaction id", "txn id", "tran id",
                "reference",
            ]):
                map_col(col, "reference")

        return df.rename(columns=col_map)

    def _df_to_transactions(self, df: pd.DataFrame) -> list[Transaction]:
        transactions = []
        for _, row in df.iterrows():
            try:
                txn = self._row_to_transaction(row)
                if txn:
                    transactions.append(txn)
            except Exception:
                continue
        return transactions

    def _row_to_transaction(self, row: pd.Series) -> Optional[Transaction]:
        def get(key: str) -> str:
            val = row.get(key, "")
            return str(val).strip() if pd.notna(val) else ""

        # ── Date ──────────────────────────────────────────────────────────────
        date_str = get("date")
        date = _parse_date(date_str)
        if not date:
            try:
                # ISO dates (YYYY-MM-DD or with time) must NOT use dayfirst
                dayfirst = not bool(_ISO_DATE_RE.match(date_str))
                date = pd.to_datetime(date_str, dayfirst=dayfirst).to_pydatetime()
                date = date.replace(tzinfo=None)
            except Exception:
                return None

        # ── Description ───────────────────────────────────────────────────────
        description = get("description")
        if not description or description.lower() in ("nan", "none", ""):
            return None

        # ── Amount + type ──────────────────────────────────────────────────────
        debit_val  = _safe_amount(get("debit"))
        credit_val = _safe_amount(get("credit"))
        amount_val = _safe_amount(get("amount"))
        direction  = get("direction").upper()  # e.g. "CR", "DR", "CREDIT", "DEBIT"

        if debit_val > 0:
            amount, txn_type = debit_val, "debit"
        elif credit_val > 0:
            amount, txn_type = credit_val, "credit"
        elif amount_val > 0:
            # Resolve type from direction column first, then heuristic
            if direction in ("CR", "CREDIT"):
                txn_type = "credit"
            elif direction in ("DR", "DEBIT"):
                txn_type = "debit"
            else:
                txn_type = _classify_row_type(description, amount_val)
            amount = amount_val
        else:
            return None

        balance_str = get("balance")
        balance = _safe_amount(balance_str) if balance_str else None

        return Transaction(
            date=date,
            description=description,
            amount=amount,
            transaction_type=txn_type,
            balance=balance,
            upi_id=_extract_upi_id(description),
            reference=get("reference") or None,
            raw=row.to_json(),
        )


def _safe_amount(val: str) -> float:
    if not val or val.lower() in ("nan", "none", "-", ""):
        return 0.0
    # Strip currency symbols and whitespace
    val = val.replace(",", "").replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
    # Handle parenthesis-negative format: (1200.00) → absolute value 1200.0
    if val.startswith("(") and val.endswith(")"):
        val = val[1:-1].strip()
    try:
        return abs(float(val))
    except ValueError:
        return 0.0
