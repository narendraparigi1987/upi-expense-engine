"""
Transfer Loop Detector.

Identifies self-transfers and internal account moves that should NOT count as
income or expenses — they are just money moving between the user's own accounts.

Algorithm:
  For each debit, look for a credit of the same amount (±1%) within 48 hours
  to/from the same UPI ID or description fragment.  Mark both sides as transfers.

Returns:
  - cleaned list with transfer transactions flagged
  - summary dict for dashboard display
"""

from datetime import timedelta
from collections import defaultdict


_TRANSFER_KEYWORDS = [
    "self transfer", "own account", "savings account", "current account",
    "neft", "rtgs", "imps", "fund transfer", "internal transfer",
    "sweep", "auto sweep",
]

_AMOUNT_TOLERANCE = 0.01   # 1% difference allowed
_TIME_WINDOW_HOURS = 48


def _is_likely_transfer_desc(description: str) -> bool:
    d = description.lower()
    return any(kw in d for kw in _TRANSFER_KEYWORDS)


def detect_transfer_loops(transactions) -> tuple[list, dict]:
    """
    Mark circular debit→credit pairs as Transfer and return a summary.

    Returns
    -------
    transactions : list
        Same list with .category set to "Transfer" for matched pairs.
    summary : dict
        {
          "transfer_pairs": int,
          "total_transfer_amount": float,
          "inflated_income": float,   # credits that were wrongly counted as income
          "inflated_expense": float,  # debits that were wrongly counted as expense
          "transfers_excluded": list[dict]
        }
    """
    credits = [t for t in transactions if t.transaction_type == "credit"]
    debits  = [t for t in transactions if t.transaction_type == "debit"]

    matched_ids: set[int] = set()
    pairs: list[dict] = []

    for debit in debits:
        if id(debit) in matched_ids:
            continue

        window_start = debit.date - timedelta(hours=_TIME_WINDOW_HOURS)
        window_end   = debit.date + timedelta(hours=_TIME_WINDOW_HOURS)

        for credit in credits:
            if id(credit) in matched_ids:
                continue
            if not (window_start <= credit.date <= window_end):
                continue

            # Amount match within tolerance
            if abs(debit.amount - credit.amount) / max(debit.amount, 1) > _AMOUNT_TOLERANCE:
                continue

            # Description or UPI-ID similarity check
            debit_desc  = (debit.description  or "").lower()
            credit_desc = (credit.description or "").lower()
            debit_upi   = (debit.upi_id  or "").lower()
            credit_upi  = (credit.upi_id or "").lower()

            is_match = (
                _is_likely_transfer_desc(debit_desc)
                or _is_likely_transfer_desc(credit_desc)
                or (debit_upi and credit_upi and debit_upi == credit_upi)
                or (debit_upi and debit_upi in credit_desc)
                or (credit_upi and credit_upi in debit_desc)
            )

            if not is_match:
                continue

            # Mark both sides
            matched_ids.add(id(debit))
            matched_ids.add(id(credit))
            debit.category  = "Transfer"
            credit.category = "Transfer"

            pairs.append({
                "date":   debit.date.strftime("%-d %b %Y"),
                "amount": debit.amount,
                "description": debit.merchant or debit.description[:40],
            })
            break  # one match per debit is enough

    total_transfer = sum(p["amount"] for p in pairs)

    return transactions, {
        "transfer_pairs":      len(pairs),
        "total_transfer_amount": round(total_transfer, 2),
        "inflated_income":     round(total_transfer, 2),
        "inflated_expense":    round(total_transfer, 2),
        "transfers_excluded":  pairs[:10],  # show top 10 in UI
        "has_transfers":       len(pairs) > 0,
    }
