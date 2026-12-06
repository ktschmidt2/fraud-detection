from __future__ import annotations

import math
from typing import Dict

REQUIRED_FIELDS = (
    "device_risk_score",
    "is_international",
    "amount_usd",
    "velocity_24h",
    "failed_logins_24h",
    "prior_chargebacks",
)


def _validate(tx: Dict) -> None:
    """Fail loudly on missing inputs instead of silently scoring them as zero risk."""
    for field in REQUIRED_FIELDS:
        if field not in tx:
            raise ValueError(f"Transaction is missing required field '{field}'")
        value = tx[field]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise ValueError(f"Transaction field '{field}' is empty")


def score_transaction(tx: Dict) -> int:
    """Return a simple fraud risk score from 0 to 100.

    Every rule only adds risk, so a riskier signal can never lower the score.
    """
    _validate(tx)
    score = 0

    # Risky devices add risk; the riskiest devices add the most.
    if tx["device_risk_score"] >= 70:
        score += 25
    elif tx["device_risk_score"] >= 40:
        score += 10

    # International transactions carry more fraud risk.
    if tx["is_international"] == 1:
        score += 15

    # High purchase amounts should matter.
    if tx["amount_usd"] >= 1000:
        score += 25
    elif tx["amount_usd"] >= 500:
        score += 10

    # Many transactions in 24 hours is a classic fraud pattern.
    if tx["velocity_24h"] >= 6:
        score += 20
    elif tx["velocity_24h"] >= 3:
        score += 5

    # Prior login failures can signal account takeover.
    if tx["failed_logins_24h"] >= 5:
        score += 20
    elif tx["failed_logins_24h"] >= 2:
        score += 10

    # Accounts with past chargebacks are more likely to have new ones.
    if tx["prior_chargebacks"] >= 2:
        score += 20
    elif tx["prior_chargebacks"] == 1:
        score += 5

    return max(0, min(score, 100))


def label_risk(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 30:
        return "medium"
    return "low"
