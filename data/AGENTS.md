# data/

## Purpose

Raw observed series for the calibration (WP13).

## Ownership

- `sources.md` — every file with its source, URL, access date, and why the USA replaced Ukraine
- `pwt110_ukr_usa.csv` — Penn World Table 11.0 subset (UKR, USA)
- `bis_us_nfc_credit.csv` — BIS credit to US non-financial corporations, % of GDP
- `fred_unrate.csv`, `fred_baa.csv`, `fred_gdpdef.csv` — FRED series as downloaded

## Local Contracts

- Files stay as downloaded (the PWT subset is the only exception, documented in `sources.md`); never edit values by hand
- A new or refreshed file needs a row in `sources.md` with the URL and access date
- Read only through `keen.calibration`

## Work Guidance

## Verification

- `uv run pytest -q tests/test_calibration.py`

## Child DOX Index

None.
