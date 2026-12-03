"""Offline replay of captured policy decisions from checksummed receipts.

This replays the policy against the archived forecast. Rebuilding the forecast
requires its model artifact, seed and complete simulator/source inputs.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from src.api.decision_view import validate_contract_graph
from src.contracts.domain import Decision, GameSnapshot, Prediction, Quote
from src.decisions.policy import Policy, evaluate


def receipt_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def replay_decision_receipt(receipt: dict[str, Any]) -> Decision:
    captured = dict(receipt)
    digest = captured.pop("receipt_sha256", None)
    if captured.get("format_version") != 1 or digest != receipt_digest(captured):
        raise ValueError("Receipt format or checksum mismatch")
    decision = Decision.model_validate(captured["decision"])
    prediction = Prediction.model_validate(captured["prediction"])
    quote = Quote.model_validate(captured["quote"])
    snapshot = GameSnapshot.model_validate(captured["snapshot"])
    validate_contract_graph(
        pd.DataFrame({"game_id": [decision.game_id]}), [snapshot], [prediction], [quote], [decision]
    )
    if decision.policy_parameters is None:
        raise ValueError("Captured policy parameters are unavailable; replay cannot infer defaults")
    policy = Policy(**decision.policy_parameters)
    if policy.version != decision.policy_version:
        raise ValueError("Policy version differs from its captured parameters")
    replayed = evaluate(
        prediction,
        quote,
        bankroll=decision.bankroll_before,
        decided_at=decision.decided_at,
        policy=policy,
    )
    if replayed.model_dump(mode="json") != decision.model_dump(mode="json"):
        raise ValueError("Policy replay differs from the captured decision")
    return replayed
