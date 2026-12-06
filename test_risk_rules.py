from pathlib import Path

import pandas as pd
import pytest

from features import build_model_frame
from risk_rules import REQUIRED_FIELDS, label_risk, score_transaction


def make_tx(**overrides):
    """A low-risk baseline transaction that scores 0; override one field per test."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# --- Labels -----------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_thresholds(score, expected):
    assert label_risk(score) == expected


# --- Each rule, including the values right at each cutoff -------------------

def test_baseline_is_zero():
    assert score_transaction(make_tx()) == 0


@pytest.mark.parametrize(
    "field, value, expected",
    [
        # Device risk (Flaw 1: high-risk devices used to subtract 25)
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("device_risk_score", 99, 25),
        # International (Flaw 2: used to subtract 15)
        ("is_international", 1, 15),
        # Amount
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        # Velocity (Flaw 3: 6+ used to subtract 20)
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        # Failed logins
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        # Prior chargebacks (Flaw 4: used to subtract 5 or 20)
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
        ("prior_chargebacks", 3, 20),
    ],
)
def test_each_rule_adds_expected_points(field, value, expected):
    assert score_transaction(make_tx(**{field: value})) == expected


# --- A riskier signal can never lower the score -----------------------------

@pytest.mark.parametrize(
    "field, values",
    [
        ("device_risk_score", [0, 39, 40, 69, 70, 100]),
        ("is_international", [0, 1]),
        ("amount_usd", [0, 499, 500, 999, 1000, 5000]),
        ("velocity_24h", [0, 2, 3, 5, 6, 20]),
        ("failed_logins_24h", [0, 1, 2, 4, 5, 20]),
        ("prior_chargebacks", [0, 1, 2, 5]),
    ],
)
def test_score_never_decreases_as_risk_increases(field, values):
    # Checked on top of a mid-risk transaction too, so clamping at 0 can't hide a decrease.
    for base in (make_tx(), make_tx(amount_usd=600, failed_logins_24h=2)):
        scores = [score_transaction({**base, field: v}) for v in values]
        assert scores == sorted(scores), f"{field} lowered the score: {scores}"


# --- Combined profiles and bounds -------------------------------------------

def test_classic_fraud_profile_is_high_risk():
    tx = make_tx(
        device_risk_score=81, is_international=1, amount_usd=1250,
        velocity_24h=6, failed_logins_24h=5,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_score_is_capped_at_100():
    tx = make_tx(
        device_risk_score=99, is_international=1, amount_usd=5000,
        velocity_24h=20, failed_logins_24h=20, prior_chargebacks=5,
    )
    assert score_transaction(tx) == 100


def test_score_is_an_int_in_range_for_numpy_values():
    # Rows from pandas arrive as numpy types; make sure that still works.
    row = pd.Series(make_tx(device_risk_score=75, is_international=1)).to_dict()
    score = score_transaction(row)
    assert isinstance(score, int)
    assert 0 <= score <= 100


# --- Missing data fails loudly ----------------------------------------------

@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_field_raises(field):
    tx = make_tx()
    del tx[field]
    with pytest.raises(ValueError, match=field):
        score_transaction(tx)


@pytest.mark.parametrize("empty", [None, float("nan")])
def test_empty_field_raises(empty):
    # e.g. a transaction whose account wasn't found in accounts.csv
    with pytest.raises(ValueError, match="prior_chargebacks"):
        score_transaction(make_tx(prior_chargebacks=empty))


# --- Against the sample data ------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def scored_sample():
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    df = build_model_frame(transactions, accounts)
    df["risk_score"] = df.apply(lambda row: score_transaction(row.to_dict()), axis=1)
    df["risk_label"] = df["risk_score"].apply(label_risk)
    df["is_fraud"] = df["transaction_id"].isin(chargebacks["transaction_id"])
    return df


def test_no_confirmed_fraud_is_labelled_low(scored_sample):
    fraud = scored_sample[scored_sample["is_fraud"]]
    assert len(fraud) == 8
    assert (fraud["risk_label"] != "low").all(), fraud[["transaction_id", "risk_score"]]


def test_most_confirmed_fraud_is_high(scored_sample):
    fraud = scored_sample[scored_sample["is_fraud"]]
    assert (fraud["risk_label"] == "high").mean() >= 0.75


def test_no_legitimate_transaction_is_high(scored_sample):
    legit = scored_sample[~scored_sample["is_fraud"]]
    assert (legit["risk_label"] != "high").all(), legit[["transaction_id", "risk_score"]]


def test_fraud_outscores_legitimate_on_average(scored_sample):
    by_group = scored_sample.groupby("is_fraud")["risk_score"].mean()
    assert by_group[True] > by_group[False]
