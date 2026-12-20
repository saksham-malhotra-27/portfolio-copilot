"""What the copilot remembers about a user across conversations."""

from enum import StrEnum

from pydantic import BaseModel, Field


class RiskAppetite(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class HoldingKind(StrEnum):
    MUTUAL_FUND = "mutual_fund"
    STOCK = "stock"


class Holding(BaseModel):
    """One fund or stock the user says they own."""

    name: str = Field(min_length=1)
    kind: HoldingKind
    # Scheme code for a fund, Yahoo ticker for a stock, when known.
    identifier: str | None = None


class UserProfile(BaseModel):
    """Facts the user shared about themselves."""

    name: str | None = None
    risk_appetite: RiskAppetite | None = None
    horizon_years: int | None = Field(default=None, gt=0)
    holdings: list[Holding] = []
    # How the user likes answers, in their own words.
    preferences: list[str] = []

    @property
    def is_empty(self) -> bool:
        return self == UserProfile()
