<div align="center">

# LRSCP - Loss Reserving on CAS Schedule P: Chain-Ladder, Mack, ODP Bootstrap and LightGBM vs Booked Reserves
### 374 Company Triangles, 6 Lines of Business, Estimated at End-1997 and Scored Against the Outcome 10 Years Later

<br/>

![Data](https://img.shields.io/badge/Data-CAS%20Schedule%20P%20374%20triangles-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Chain--Ladder%20%7C%20Mack%20%7C%20ODP%20%7C%20Cape%20Cod%20%7C%20LightGBM-0F766E?style=flat-square)
![Accuracy](https://img.shields.io/badge/Incurred%20CL%20median%20error-21.6%25-0F766E?style=flat-square)
![Coverage](https://img.shields.io/badge/Nominal%2090%25%20interval%20coverage-67%25%20to%2071%25-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**A reserving backtest on real insurer data: every US company triangle in the CAS database that passes quality checks is reserved with what was known at the end of 1997, then compared with what was actually paid, reported and booked by 2006.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>374</h2><sub>company triangles, 6 lines, $199.6B net premium</sub></td>
<td align="center"><h2>21.6%</h2><sub>median error, reported-incurred chain-ladder</sub></td>
<td align="center"><h2>26.6%</h2><sub>median error, paid chain-ladder</sub></td>
<td align="center"><h2>67% / 71%</h2><sub>outcomes inside the nominal 90% Mack / ODP interval</sub></td>
<td align="center"><h2>20%</h2><sub>outcomes below the ODP 5th percentile</sub></td>
<td align="center"><h2>+8.7%</h2><sub>1997 booked reserves above their 2006 re-estimate</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Selection Audit](#data-selection-audit)
6. [Data Dictionary, Methods & Hyperparameters](#data-dictionary-methods--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [FAQ](#faq)
15. [Author](#author)

---

## Problem & Protocol

A property and casualty insurer must hold enough money to pay every claim that has already occurred but is not yet settled. That reserve is often the largest item on its balance sheet, and it is an estimate. Actuaries produce it with development methods (chain-ladder and its variants), and regulators such as Solvency II also ask for a range (Mack, ODP bootstrap). How accurate are those estimates, and are the ranges honest?

`LRSCP` answers with the CAS Loss Reserving Database (Meyers and Shi, 2011): the NAIC Schedule P filings of US insurers for accident years 1988 to 1997, with ten years of development for each one. The upper triangle is what was known at the end of 1997; the lower triangle is what happened next.

- **Valuation date.** 31 December 1997. Every method uses only cells with accident year + lag - 1 ≤ 1997.
- **Outcome.** The value at development lag 10 (calendar years 1998 to 2006). Each method is scored against the quantity it forecasts: paid at lag 10 for paid methods, reported incurred at lag 10 for the incurred chain-ladder, and the company's own booked estimate at lag 10 for its 1997 booked reserve (the Schedule P reserve-development view).
- **Error.** (estimated reserve - realized reserve) / realized reserve, per company and line; > 0 means over-reserved.
- **Seven methods.** Company booked reserve, chain-ladder on paid and on reported incurred, Cape Cod, an industry-pooled LightGBM, and two stochastic methods (Mack, ODP bootstrap) whose 90% intervals are checked for coverage.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Schedule P Loader** | Six CAS files, part-letter suffixes normalized, schema and uniqueness checks | One table of 77,900 cells |
| **Quality Selection** | Full 10x10 square, positive net premium, positive paid at lag 10, clean known triangle, positive outcome on all three bases | 374 usable triangles; every exclusion counted |
| **Chain-Ladder & Cape Cod** | Volume-weighted factors that only see known cells | Tested against the Taylor-Ashe benchmark of Mack (1993) |
| **Mack Standard Error** | Full process + parameter error with the Mack tail extrapolation of sigma | Reproduces 18,680,856 and 2,447,095 on Taylor-Ashe |
| **ODP Bootstrap** | England-Verrall residual resampling with gamma process error, vectorized over 1,000 simulations | A full predictive distribution per triangle in milliseconds |
| **Pooled LightGBM** | One model per line, trained on every known (accident year, lag, horizon) cell of every company | Tests whether industry-wide learning beats each company's own triangle |
| **Calibration Audit** | Percentile of the outcome, coverage, tail shares, Kolmogorov-Smirnov test | Measures whether reserve ranges are honest |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Actuarial methods** | Own `numpy` code for chain-ladder, Cape Cod, Mack and the ODP bootstrap; `scipy.stats` for lognormal percentiles, KS and Wilcoxon tests |
| **Machine learning** | `lightgbm` (pooled incremental loss ratio model) |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (15 tests: schema, exclusion rules, exact chain-ladder on a deterministic square, Taylor-Ashe benchmark, no use of unknown cells, Cape Cod equivalence, ODP fitted values and mean, pooled-model leakage guard, percentile maths, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["CAS Schedule P, 6 lines (77,900 cells)"] --> B["Quality selection: 374 full squares"]
    B --> C["Upper triangle known at end-1997"]
    B --> D["Lower triangle: outcome to 2006"]
    C --> E["Booked, chain-ladder paid and incurred, Cape Cod"]
    C --> F["Pooled LightGBM per line"]
    C --> G["Mack SE and ODP bootstrap"]
    E --> H["Errors by line, method, accident year"]
    F --> H
    G --> I["Percentile, coverage, KS test"]
    D --> H
    D --> I
    H --> J["300 DPI PNGs & Plotly dashboard"]
    I --> J

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style D fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style G fill:#FEF3C7,stroke:#B45309,color:#0F172A
```

### No-Leakage Sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as Upper triangle (calendar years up to 1997)
    participant M as Reserving methods
    participant L as Lower triangle (1998 to 2006)
    U->>M: Paid, reported and booked cells, net premium
    Note over M: development factors, pooled training rows and bootstrap residuals use known cells only
    M->>M: Reserve per accident year and predictive distribution
    L-->>M: Realized value at lag 10, used only for scoring
```

---

## Data Selection Audit

| Line | Companies | Excluded | Kept |
|---|---:|---:|---:|
| Private passenger auto | 146 | 57 | 89 |
| Commercial auto | 158 | 72 | 86 |
| Workers' compensation | 132 | 74 | 58 |
| Other liability | 239 | 127 | 112 |
| Medical malpractice | 34 | 21 | 13 |
| Product liability | 70 | 54 | 16 |
| **Total** | **779** | **405** | **374** |

Exclusion reasons: zero or negative net premium in some accident year (326 companies, mostly groups that cede the whole line), no paid loss at lag 10 (53), negative paid or zero incurred in the known triangle (21), no realized reserve on one of the three bases (5).

---

## Data Dictionary, Methods & Hyperparameters

| Field | Definition |
|---|---|
| `CumPaidLoss` | Cumulative paid losses and defence and cost containment expenses, net of reinsurance |
| `IncurLoss` | Booked incurred: paid + case reserves + bulk and IBNR reserves |
| `BulkLoss` | Bulk and IBNR reserves; reported incurred = `IncurLoss` - `BulkLoss` |
| `EarnedPremNet` | Net earned premium of the accident year |

| Method | Forecast at lag 10 | Scored against |
|---|---|---|
| Company booked reserve | Booked incurred at the 1997 diagonal - paid | Booked incurred at lag 10 - paid at 1997 |
| Chain-ladder, paid | Paid | Paid at lag 10 |
| Chain-ladder, reported incurred | Reported incurred | Reported incurred at lag 10 |
| Cape Cod, paid | Paid | Paid at lag 10 |
| Pooled LightGBM, paid | Paid | Paid at lag 10 |
| Mack, ODP bootstrap | Paid (distribution) | Paid at lag 10 |

| Parameter | Value |
|---|---|
| Valuation / outcome | 31 Dec 1997 / development lag 10 (1998 to 2006) |
| Mack interval | Lognormal matched to the chain-ladder mean and Mack SE, central 90% |
| ODP bootstrap | 1,000 simulations, 53 non-corner residuals, df-adjusted, gamma process error |
| LightGBM | 300 rounds, learning rate 0.03, 15 leaves, min child 30, row and column subsampling 0.8 |
| LightGBM features | lag, horizon, paid / premium, reported / premium, booked / premium, case reserves / paid, log premium |
| Tolerance band | ±10% of the realized reserve |

---

## Mathematical Formulation

### 1. Chain-Ladder

$$\hat f_j = \frac{\sum_{i \le 8-j} C_{i,j+1}}{\sum_{i \le 8-j} C_{i,j}}, \qquad \hat C_{i,9} = C_{i,9-i}\prod_{j=9-i}^{8}\hat f_j, \qquad \hat R_i = \hat C_{i,9} - P_{i,9-i}$$

with $C$ the paid or reported triangle and $P$ the paid triangle.

### 2. Mack (1993) Standard Error of the Total Reserve

$$\widehat{\text{mse}}(\hat R) = \sum_{i}\left[\hat C_{i,9}^2\sum_{k=9-i}^{8}\frac{\hat\sigma_k^2}{\hat f_k^2}\left(\frac{1}{\hat C_{i,k}} + \frac{1}{S_k}\right) + 2\,\hat C_{i,9}\sum_{l>i}\hat C_{l,9}\sum_{k=9-i}^{8}\frac{\hat\sigma_k^2/\hat f_k^2}{S_k}\right]$$

### 3. Cape Cod

$$\text{ELR} = \frac{\sum_i P_{i,9-i}}{\sum_i \pi_i / \text{CDF}_i}, \qquad \hat R_i = \text{ELR}\cdot\pi_i\left(1 - \frac{1}{\text{CDF}_i}\right)$$

### 4. ODP Bootstrap (England and Verrall, 2002)

$$r_{ij} = \frac{X_{ij} - m_{ij}}{\sqrt{m_{ij}}}\sqrt{\frac{n}{n-p}}, \quad \phi = \frac{\sum r_{ij}^2}{n-p}, \quad X^*_{ij} = m_{ij} + r^*\sqrt{m_{ij}}, \quad Y_{ij} \sim \text{Gamma}\left(\frac{\mu^*_{ij}}{\phi}, \phi\right)$$

with $n = 55$ known cells and $p = 19$ parameters.

### 5. Calibration

$$u = \hat F(R_{\text{realized}}), \qquad u \sim U(0,1) \text{ if the predictive distribution is right}$$

---

## Results

All 374 triangles (error in % of the realized reserve):

| Method | Median error | Median absolute error | Within ±10% | Aggregate error |
|---|---:|---:|---:|---:|
| Company booked reserve | +19.6 | 26.8 | 21.7% | +8.7 |
| Chain-ladder, paid | +10.3 | 26.6 | 20.1% | +13.1 |
| **Chain-ladder, reported incurred** | **-3.3** | **21.6** | **24.3%** | **+1.2** |
| Cape Cod, paid | +12.9 | 26.9 | 20.9% | +14.8 |
| Pooled LightGBM, paid | +16.9 | 27.2 | 19.5% | +6.1 |

Median absolute error by line:

| Line | Booked | CL paid | CL incurred | Cape Cod | LightGBM |
|---|---:|---:|---:|---:|---:|
| Private passenger auto (89) | 19.6 | 20.8 | **11.6** | 23.8 | 22.4 |
| Commercial auto (86) | 21.6 | 24.9 | **20.7** | 25.7 | 24.4 |
| Workers' compensation (58) | 27.4 | 24.7 | **18.8** | 32.5 | 25.8 |
| Other liability (112) | 45.5 | 39.5 | 35.2 | **33.0** | 39.2 |
| Medical malpractice (13) | 39.6 | 40.7 | 33.5 | **18.7** | 24.7 |
| Product liability (16) | 35.0 | **24.5** | 28.1 | 33.8 | 40.9 |

Paired comparison with the paid chain-ladder (Wilcoxon signed-rank on absolute errors):

| Method | Median gap (pp) | Closer than paid CL | p-value |
|---|---:|---:|---:|
| Chain-ladder, reported incurred | -4.8 | 57.8% | 0.00002 |
| Company booked reserve | +1.0 | 47.9% | 0.68 |
| Cape Cod, paid | +0.6 | 48.9% | 0.89 |
| Pooled LightGBM, paid | +0.3 | 49.7% | 0.82 |

Calibration of the paid predictive distributions (nominal 90% interval):

| Line | Mack coverage | ODP coverage | ODP below 5th pct | ODP above 95th pct | Median percentile (ODP) |
|---|---:|---:|---:|---:|---:|
| Private passenger auto | 62.9% | 61.8% | 33.7% | 4.5% | 0.15 |
| Commercial auto | 75.6% | 80.2% | 12.8% | 7.0% | 0.37 |
| Workers' compensation | 50.0% | 55.2% | 31.0% | 13.8% | 0.23 |
| Other liability | 72.1% | 80.4% | 10.7% | 8.9% | 0.47 |
| **All lines** | **66.8%** | **71.4%** | **20.3%** | **8.3%** | **0.36** |

Kolmogorov-Smirnov test of uniform percentiles over all lines: p < 10⁻¹¹ for both methods.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard** (error distributions, outcome percentiles, coverage by line): [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/lrscp_loss_reserving_study.ipynb`](notebooks/lrscp_loss_reserving_study.ipynb)

<div align="center">
  <img src="images/lrscp_error_by_line.png" alt="Reserve error by line" width="95%"/>
  <br/>
  <sub>Figure 1: Median absolute reserve error by line and method, and the spread of signed errors over all 374 triangles.</sub>
</div>
<br/>
<div align="center">
  <img src="images/lrscp_interval_calibration.png" alt="Interval calibration" width="95%"/>
  <br/>
  <sub>Figure 2: Percentile of the realized reserve in the 1997 Mack and ODP distributions (flat at 10% if calibrated), and 90% interval coverage by line.</sub>
</div>
<br/>
<div align="center">
  <img src="images/lrscp_accident_year_paths.png" alt="Accident-year errors and paid development" width="95%"/>
  <br/>
  <sub>Figure 3: Aggregate error by accident year, and paid development of the largest workers' compensation triangle (known, projected, realized).</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Install dependencies
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt

# Download the six CAS files into data/raw/ (public, no account needed)
foreach ($line in "ppauto","comauto","wkcomp","othliab","medmal","prodliab") {
  curl.exe -L -o "data/raw/${line}_pos.csv" "https://www.casact.org/sites/default/files/2021-04/${line}_pos.csv"
}

.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

A full run takes about 30 seconds.

---

## Project Structure

```text
LRSCP/
├── artifacts/
│   ├── dashboard.html                    # Plotly HTML dashboard
│   └── results.json                      # Full metrics export
├── data/
│   └── raw/                              # Six CAS Schedule P CSV files (git-ignored)
├── images/
│   ├── lrscp_accident_year_paths.png
│   ├── lrscp_error_by_line.png
│   └── lrscp_interval_calibration.png
├── notebooks/
│   └── lrscp_loss_reserving_study.ipynb
├── src/
│   ├── core/
│   │   ├── lrscp_config.py               # Lines, methods, outcome basis, settings
│   │   └── lrscp_contracts.py            # Typed domain contracts
│   ├── ingestion/
│   │   └── schedule_p_loader.py          # CSV reading, column normalization, schema checks
│   ├── features/
│   │   └── triangle_builder.py           # 10x10 squares, known-cell mask, quality selection
│   ├── modeling/
│   │   ├── chain_ladder_methods.py       # Chain-ladder, Cape Cod, Mack SE, lognormal maths
│   │   ├── odp_bootstrap.py              # England-Verrall bootstrap, vectorized
│   │   ├── pooled_development_model.py   # Industry-pooled LightGBM per line
│   │   └── reserve_estimators.py         # Every method on every triangle
│   ├── evaluation/
│   │   └── reserve_evaluation.py         # Accuracy, accident years, calibration, paired tests
│   └── visualization/
│       ├── lrscp_plotly_dashboard.py
│       └── lrscp_static_figures.py
├── tests/
│   ├── test_elmas_compliance.py
│   └── test_lrscp_triangles_and_methods.py
├── ELMAS.md                              # ElmasCore development charter
├── main.py                               # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                               # One-click runner
```

---

## Scientific Conclusion

1. **Case reserves carry information that paid losses do not.** The chain-ladder on reported incurred losses has the lowest median error (21.6% against 26.6% for paid), is closer than the paid chain-ladder on 58% of triangles (Wilcoxon p = 0.00002), and is almost unbiased in aggregate (+1.2%). The gain is largest in private passenger auto (11.6% vs 20.8%) and workers' compensation (18.8% vs 24.7%).
2. **Machine learning pooled across the industry does not beat each company's own triangle.** The LightGBM trained on every known development cell of every company in the line is closer than the paid chain-ladder on 49.7% of triangles (p = 0.82). It relies mostly on the case-reserve ratio and company size, and overshoots the small amounts left on old accident years.
3. **Reserve ranges are too narrow and centred too high.** The nominal 90% intervals of Mack and the ODP bootstrap contain the outcome for only 67% and 71% of triangles, and 20% of outcomes fall below the ODP 5th percentile (5% expected). The paid chain-ladder over-reserves: the outcome sits in the lower half of the distribution in most lines. Meyers (2015) found the same on this database and traced it to claims being settled faster over time, a trend the chain-ladder cannot see.
4. **Companies held more than they needed.** Booked reserves at the end of 1997 were 8.7% above the companies' own estimates ten years later (median +19.6%), with large redundancies in other liability, workers' compensation and medical malpractice, and a deficiency in product liability (-11.2%).

Limitations: lag 10 is not the ultimate for long-tail lines (some claims are still open after ten years), so the realized reserve on the paid basis understates the true one for workers' compensation and medical malpractice; a single valuation date in a single market cycle; small samples for medical malpractice (13) and product liability (16); groups with zero net premium in some year are excluded, which removes some fronting and run-off companies.

---

## Roadmap

- [x] Quality-checked selection of 374 triangles with exclusion audit
- [x] Chain-ladder, Cape Cod, Mack and ODP bootstrap with benchmark tests
- [x] Industry-pooled LightGBM and paired significance tests
- [ ] Bayesian changing settlement-rate model (Meyers, 2015) to correct the paid bias
- [ ] Tail factors beyond lag 10 for long-tail lines
- [ ] Recalibrated intervals (scaling sigma on past validation diagonals)
- [ ] Joint paid and incurred methods (Munich chain-ladder)

---

## FAQ

**Why is the booked reserve scored against a different outcome?**  
The booked reserve covers the whole future of the claims, including what is still open after ten years. Comparing it with paid losses at lag 10 would count that tail as an error. The company's own booked estimate at lag 10 is the standard Schedule P measure of reserve development.

**Why does the paid chain-ladder over-reserve?**  
It assumes recent accident years will be paid at the same speed as older ones. If settlement speeds up, as Meyers (2015) found for this period, factors estimated on older years overstate the payments still to come.

**Could the LightGBM be tuned to win?**  
Perhaps on one line, but the triangle offers few independent observations per company: the gain would have to come from cross-company information, and here the paired test shows none.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
