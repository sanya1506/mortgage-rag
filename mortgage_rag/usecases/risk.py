"""Explainable rule-based risk tiering (auditable for compliance; no LLM involved)."""

from __future__ import annotations


def risk_points(
    credit: int | None, ltv: float | None, dti: float | None, balloon: bool, status: str | None
) -> list[str]:
    reasons: list[str] = []
    if credit is not None:
        if credit < 640:
            reasons += ["credit score < 640"] * 2
        elif credit < 700:
            reasons.append("credit score 640-699")
    if ltv is not None:
        if ltv > 95:
            reasons += ["LTV > 95%"] * 2
        elif ltv > 80:
            reasons.append("LTV 80-95%")
    if dti is not None:
        if dti > 45:
            reasons += ["DTI > 45%"] * 2
        elif dti > 36:
            reasons.append("DTI 36-45%")
    if balloon:
        reasons.append("balloon payment")
    if status in {"delinquent", "default"}:
        reasons += [f"loan status {status}"] * 3
    return reasons


def risk_tier(
    credit: int | None, ltv: float | None, dti: float | None, balloon: bool, status: str | None
) -> str:
    """>= 4 points high, >= 2 medium, else low."""
    points = len(risk_points(credit, ltv, dti, balloon, status))
    return "high" if points >= 4 else "medium" if points >= 2 else "low"
