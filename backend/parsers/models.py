from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Transaction:
    date: datetime
    description: str
    amount: float
    transaction_type: str  # "debit" | "credit"
    balance: Optional[float] = None
    upi_id: Optional[str] = None
    reference: Optional[str] = None
    category: Optional[str] = None
    subcategory: Optional[str] = None
    merchant: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    raw: str = ""
