"""
Subscription Creep Detector.

Algorithm:
  1. Group debit transactions by normalized merchant name.
  2. Compute inter-transaction intervals; low CV → recurring.
  3. Classify cycle: weekly / monthly / quarterly / annual.
  4. Confirm it is a subscription-like merchant (not a utility bill or pharmacy).
  5. Compute next expected payment date.
  6. Flag "creep" if:
     - Amount has increased over time (price creep)
     - New subscriptions appeared in last 60 days
     - Total subscription spend > 15% of monthly income
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import statistics
import re

from .categorizer import CATEGORIES


# ── True subscription services (whitelist approach) ───────────────────────────
# Only flag recurring charges from known/likely subscription merchants.
# Utility bills, pharmacy, petrol etc. recur but are NOT subscriptions.

SUBSCRIPTION_KEYWORDS = [
    # Streaming OTT
    "netflix", "hotstar", "disney", "prime video", "amazon prime",
    "zee5", "sonyliv", "voot", "jiocinema", "jio cinema",
    "discovery plus", "mubi", "lionsgate", "aha", "sun nxt",
    "hoichoi", "stage ott", "klikk", "shemaroo",
    # Music
    "spotify", "apple music", "gaana", "wynk", "jiosaavn", "saavn",
    "hungama music", "youtube premium",
    # Cloud / software
    "apple.com", "icloud", "google one", "google play",
    "dropbox", "microsoft 365", "adobe", "onedrive",
    "notion", "canva", "figma", "slack",
    # Fitness (metro + tier-2 gym chains)
    "cultfit", "cult fit", "healthify", "cure.fit",
    "anytime fitness", "gold gym", "snap fitness",
    # Telecom monthly plans (recharge = recurring subscription)
    "jio", "airtel", "bsnl", "vi ", "vodafone idea",
    "act fibernet", "hathway broadband",
    "mobile recharge", "paytm recharge",
    # Education subscriptions
    "byju", "unacademy", "vedantu", "coursera", "udemy",
    "whitehat jr", "toppr", "upgrad", "simplilearn",
    "linkedin learning", "great learning",
    # Finance — SIP / insurance / loan EMI (all are recurring)
    "insurance", "lic ", "sbi life", "hdfc life", "icici pru",
    "max life", "bajaj allianz", "star health", "care health",
    "niva bupa", "aditya birla health",
    "zerodha", "groww", "upstox", "smallcase", "paytm money",
    "emi", "loan repay", "loan emi",
    # Gaming subscriptions
    "playstation plus", "xbox game pass", "mpl pro",
]

# Merchants that recur regularly but are NOT subscriptions
_NOT_SUBSCRIPTION_KEYWORDS = [
    # Electricity boards (all states)
    "electricity", "bescom", "msedcl", "bses", "tata power",
    "adani electricity", "torrent power", "cesc", "wbsedcl", "kseb",
    "tangedco", "tneb", "apepdcl", "tsspdcl", "jvvnl", "avvnl",
    "mpez", "uppcl", "dhbvn", "uhbvn", "pspcl",
    "nesco", "southco", "wesco", "cesu", "gescom", "hescom",
    "mescom", "chamundeshwari",
    # Water & sewerage
    "water board", "water bill", "bwssb", "cwsb", "cmwssb",
    # Gas cylinders / piped gas
    "indane", "hp gas", "bharat gas", "mahanagar gas",
    "mgl", "igl", "gujarat gas", "piped gas",
    # Pharmacy / medical (recur but not subscriptions)
    "pharmacy", "medical store", "chemist",
    "medplus", "apollo pharmacy", "netmeds", "1mg", "pharmeasy",
    # Housing payments
    "house rent", "flat rent", "room rent", "rent",
    "society maintenance", "maintenance charges",
    # Fuel
    "petrol", "diesel", "fuel", "indian oil", "bpcl", "hpcl",
    # Groceries / daily needs
    "vegetable", "sabzi", "grocery", "kirana", "provision",
    "milk", "dairy", "eggs",
    # Domestic help / salaries
    "salary", "househelp", "maid", "cook salary", "domestic",
    # Generic transfers
    "neft", "rtgs", "imps",
]

SUBSCRIPTION_CATEGORIES = {"Entertainment", "Education", "Finance"}


@dataclass
class Subscription:
    merchant: str
    category: str
    amounts: list[float]
    dates: list[datetime]
    cycle: str           # "weekly" | "monthly" | "quarterly" | "annual"
    avg_amount: float
    latest_amount: float
    first_seen: datetime
    last_seen: datetime
    next_expected: Optional[datetime]
    is_new: bool
    has_price_increase: bool
    price_increase_pct: float
    total_spent: float


def _normalize_merchant(name: str) -> str:
    name = name.lower()
    name = re.sub(r"\d+", "", name)
    name = re.sub(r"\b(pvt|ltd|inc|llp|technologies|services|india)\b", "", name)
    name = re.sub(r"[^a-z\s]", " ", name)
    return " ".join(name.split())


def _regularised_cv(intervals: list[float]) -> float:
    """
    Bayesian-regularised coefficient of variation.

    With few observations the raw CV is unreliable — 2 identical payments
    always gives CV=0 (falsely certain) while 5 slightly-irregular ones
    give CV=0.38 (falsely noisy).

    We shrink the raw CV toward a neutral prior of 0.25 using a weight
    proportional to sample size, so small-n estimates are conservative:

        cv_reg = (n * cv_raw + k * cv_prior) / (n + k)

    where k=3 is the pseudo-count (strength of the prior).
    """
    n = len(intervals)
    if n == 0:
        return 1.0
    mean_i = statistics.mean(intervals)
    if mean_i <= 0:
        return 1.0
    cv_raw = statistics.stdev(intervals) / mean_i if n >= 2 else 0.0
    cv_prior = 0.25
    k = 3
    return (n * cv_raw + k * cv_prior) / (n + k)


def _detect_cycle(dates: list[datetime]) -> str:
    if len(dates) < 2:
        return "irregular"
    sorted_dates = sorted(dates)
    intervals = [
        (sorted_dates[i + 1] - sorted_dates[i]).days
        for i in range(len(sorted_dates) - 1)
    ]
    mean_interval = statistics.mean(intervals)
    cv = _regularised_cv([float(x) for x in intervals])

    # Tighter threshold: regularised CV keeps sparse data from gaming this check
    if cv > 0.38:
        return "irregular"
    if 5 <= mean_interval <= 10:
        return "weekly"
    if 25 <= mean_interval <= 35:
        return "monthly"
    if 80 <= mean_interval <= 100:
        return "quarterly"
    if 350 <= mean_interval <= 380:
        return "annual"
    return "irregular"


def _next_payment(last_date: datetime, cycle: str) -> Optional[datetime]:
    offsets = {"weekly": 7, "monthly": 30, "quarterly": 91, "annual": 365}
    days = offsets.get(cycle)
    return last_date + timedelta(days=days) if days else None


def _is_subscription(merchant: str, category: str) -> bool:
    m = merchant.lower()
    # Explicitly exclude utility / grocery / pharmacy recurrences
    if any(kw in m for kw in _NOT_SUBSCRIPTION_KEYWORDS):
        return False
    # Category-based inclusion
    if category in SUBSCRIPTION_CATEGORIES:
        return True
    # Keyword-based inclusion
    return any(kw in m for kw in SUBSCRIPTION_KEYWORDS)


def detect_subscriptions(transactions, cutoff_days: int = 60) -> list[Subscription]:
    now = datetime.now()
    cutoff_date = now - timedelta(days=cutoff_days)

    groups: dict[str, list] = {}
    for txn in transactions:
        if txn.transaction_type != "debit":
            continue
        key = _normalize_merchant(txn.merchant or txn.description)
        if not key:
            continue
        groups.setdefault(key, []).append(txn)

    subscriptions = []
    for merchant_key, txns in groups.items():
        if len(txns) < 2:
            continue

        dates = [t.date for t in txns]
        cycle = _detect_cycle(dates)
        if cycle == "irregular":
            continue

        amounts = [t.amount for t in txns]
        category = txns[0].category or "Other"
        display_merchant = txns[0].merchant or merchant_key.title()

        if not _is_subscription(display_merchant, category):
            continue

        sorted_txns = sorted(txns, key=lambda t: t.date)
        last_date = sorted_txns[-1].date
        latest_amount = sorted_txns[-1].amount
        avg_amount = statistics.mean(amounts)
        total_spent = sum(amounts)
        first_seen = min(dates)
        last_seen = max(dates)

        has_price_increase = False
        price_increase_pct = 0.0
        if len(amounts) >= 3:
            first_avg = statistics.mean(amounts[:2])
            last_avg  = statistics.mean(amounts[-2:])
            if last_avg > first_avg * 1.05:
                has_price_increase = True
                price_increase_pct = round((last_avg - first_avg) / first_avg * 100, 1)

        subscriptions.append(Subscription(
            merchant=display_merchant,
            category=category,
            amounts=amounts,
            dates=sorted(dates),
            cycle=cycle,
            avg_amount=round(avg_amount, 2),
            latest_amount=latest_amount,
            first_seen=first_seen,
            last_seen=last_seen,
            next_expected=_next_payment(last_date, cycle),
            is_new=first_seen >= cutoff_date,
            has_price_increase=has_price_increase,
            price_increase_pct=price_increase_pct,
            total_spent=round(total_spent, 2),
        ))

    return sorted(subscriptions, key=lambda s: s.avg_amount, reverse=True)


def subscription_summary(subscriptions: list[Subscription], monthly_income: float = 0) -> dict:
    cycle_monthly = {
        "monthly": 1, "weekly": 4.33, "quarterly": 1/3, "annual": 1/12,
    }
    total_monthly = sum(
        s.avg_amount * cycle_monthly.get(s.cycle, 0)
        for s in subscriptions
    )
    income_pct = round(total_monthly / monthly_income * 100, 1) if monthly_income > 0 else 0

    return {
        "total_subscriptions": len(subscriptions),
        "estimated_monthly_cost": round(total_monthly, 2),
        "income_percentage": income_pct,
        "new_subscriptions": [s.merchant for s in subscriptions if s.is_new],
        "price_increases": [
            {"merchant": s.merchant, "increase_pct": s.price_increase_pct}
            for s in subscriptions if s.has_price_increase
        ],
        "alert": income_pct > 15,
    }
