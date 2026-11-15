# Data sources

All files were downloaded on 2026-11-15. They are stored unchanged, except `pwt110_ukr_usa.csv`, which is a subset of
the original workbook (see below).

| File | Content | Source |
|------|---------|--------|
| `pwt110_ukr_usa.csv` | Penn World Table 11.0, rows for Ukraine (UKR) and the USA, columns `countrycode, year, rgdpna, emp, pop, rnna, labsh, delta, irr, csh_i, i_irr` | Groningen Growth and Development Centre, Penn World Table version 11.0, `pwt110.xlsx`, sheet `Data`; https://doi.org/10.34894/FABVLR (file https://dataverse.nl/api/access/datafile/554105) |
| `bis_us_nfc_credit.csv` | United States, credit to non-financial corporations from all sectors, market value, % of GDP, adjusted for breaks, quarterly (series `Q.US.N.A.M.770.A`) | BIS total credit statistics, https://stats.bis.org/api/v2/data/dataflow/BIS/WS_TC/2.0/Q.US.N.A.M.770.A?format=csv |
| `fred_unrate.csv` | US civilian unemployment rate, %, monthly (`UNRATE`) | U.S. Bureau of Labor Statistics via FRED, https://fred.stlouisfed.org/series/UNRATE |
| `fred_baa.csv` | Moody's seasoned Baa corporate bond yield, %, monthly (`BAA`) | Moody's via FRED, https://fred.stlouisfed.org/series/BAA |
| `fred_gdpdef.csv` | US GDP implicit price deflator, index 2017 = 100, quarterly (`GDPDEF`) | U.S. Bureau of Economic Analysis via FRED, https://fred.stlouisfed.org/series/GDPDEF |

## Why the USA and not Ukraine

Ukraine was checked first. Penn World Table 11.0 covers Ukraine from 1990, but its labour share takes a single
constant value from 1995 to 2023 (imputed, not measured), the internal rate of return sits at its lower bound in nine
years, and real GDP, employment and the capital stock all fall over 1990–2023 (−53%, −38%, −26%), which contradicts
the balanced-growth assumptions of the model (α + β > 0). The BIS total credit statistics have no Ukrainian series for
credit to non-financial corporations (the API returns "No results for query" for borrower country `UA`). The USA has
long, consistent series for every variable the model needs.

## Variables used

- ω: PWT `labsh` (share of labour compensation in GDP)
- λ: 1 − `UNRATE`/100, annual mean
- d: BIS credit to non-financial corporations / GDP, annual mean
- r: `BAA`/100 minus the log change of the annual mean `GDPDEF`
- α: mean log growth of `rgdpna`/`emp`; β: mean log growth of the labour force `emp`/λ
- δ: PWT `delta`; ν: PWT `rnna`/`rgdpna`
