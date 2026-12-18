"""Mutual fund schemes as the fund APIs describe them."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class SchemeSearchResult(BaseModel):
    """A mutual fund scheme from a name search."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    scheme_code: str = Field(validation_alias="schemeCode")
    name: str = Field(validation_alias="schemeName")


class AmfiScheme(BaseModel):
    """One Direct Growth scheme in the AMFI file."""

    model_config = ConfigDict(frozen=True)

    scheme_code: str
    scheme_name: str
    category: str
    nav_date: date
