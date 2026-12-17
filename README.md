# Systematic Equity Investment Framework

[![Lint and format](https://img.shields.io/github/actions/workflow/status/TheQuantFather/quant-systematic-equity/ci.yml?branch=main&label=lint%20%26%20format)](https://github.com/TheQuantFather/quant-systematic-equity/actions/workflows/ci.yml)&nbsp;![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)&nbsp;![CVXPY](https://img.shields.io/badge/optimiser-CVXPY-1f6feb)&nbsp;![SQLite](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)

A personal research project: a complete system for choosing and managing a portfolio of large US stocks by data and rules rather than judgement calls. It is written in Python and runs from raw company filings to a finished, tradeable portfolio.

**What it does**
- Reads company accounts straight from SEC filings and keeps each figure as it was known on each past date.
- Scores about 1,000 large US stocks (the Russell 1000) on 40+ measures, such as profitability, value, growth and momentum, and combines them into 11 research models.
- Measures risk with a factor risk model: how stocks tend to move together through the market, their industry and their style.
- Builds portfolios with an optimiser that balances expected return against risk within set limits, and tests them month by month on past data.
- Shows the results in a research dashboard.

**Key design choices, and why**
- **Only what was known at the time.** Prices, filings, index membership and risk estimates carry the date they became public, so a backtest sees only what was known then. Most of the work goes here, because getting it wrong is the usual reason a backtest looks better than reality. The research settings themselves were chosen with hindsight, and the backtest says so.
- **One permanent ID per security.** Tickers and ISINs change over the years; an internal ID does not, so price and accounts histories never break.
- **Research settings as data, not code.** Factors, models and their weights live in versioned reference data, and every weight change is dated, so each research change is recorded and reviewable.
- **A fixed build order.** Signals that depend on the risk model are built after it, never inside it, so nothing feeds on itself.
- **Simple storage.** Each stage writes its own SQLite database and reads only from earlier stages.

**How it was built.** One person built it. I set the design, research questions and data rules; much of the code was written with AI coding assistants (mainly Claude Code) under that direction, and every change goes through tests and review.

The code lives in a private repository (~119k lines of Python, 2,300+ tests). This repository is a **showcase**: an overview, sample output and a few reference modules. Those modules import the private data layers, so they don't run on their own, and some are earlier snapshots (see the [code tour](#code-tour)).

---

## Showcase

| | |
|---|---|
| **[Core Active — strategy backtest](https://thequantfather.github.io/quant-systematic-equity/reports/core_active_backtest.html)** | A benchmark-relative US large-cap strategy: 3% tracking-error limit and ±2pp stock, sector and industry bands against a capped Russell 1000. Monthly walk-forward on point-in-time data since October 2021, with factor and sector attribution, a risk-forecast check, cost and bootstrap tests, and a plain statement of what the numbers can't tell you. Simulated: today's model settings are applied to the whole period, so expect live results to be weaker. |
| **[Research dashboard — screenshots](https://thequantfather.github.io/quant-systematic-equity/reports/dashboard.html)** | Five views from the private Streamlit app: company returns and financials, optimiser sector bets, market leadership and data health. |
| **[AI sub-themes — momentum vs valuation](https://thequantfather.github.io/quant-systematic-equity/reports/ai_themes_compare.html)** *(October 2026)* | Four baskets within the AI trade (semiconductors, AI industrials, AI power, cybersecurity) compared on the platform's momentum, value and quality scores, returns, risk and crowding, with a sourced written read. |
| **[AI Industrials — thematic research](https://thequantfather.github.io/quant-systematic-equity/reports/ai_industrials_theme.html)** *(May 2026)* | One basket in depth. A Claude Code workflow queries the platform's point-in-time signals, risk exposures and fundamentals for a basket, then adds a sourced bull/bear narrative. |
| **[Research note — macro risk overlay](https://thequantfather.github.io/quant-systematic-equity/reports/macro_risk_overlay.html)** *(November 2026)* | Would adding rates, oil and other macro factors improve the risk model's forecasts? Tested and rejected: no gain for realistic portfolios. Includes a look-ahead problem found in monthly macro data. |

---

## System at a glance

Each stage writes its own database and reads only from upstream ones. Factors, models and strategies are defined in config files, so adding one is a config change, not a code change.

```mermaid
flowchart LR
    subgraph SRC["Sources"]
        EDGAR["SEC EDGAR<br/>10-K · 10-Q · N-PORT"]
        ISH["iShares holdings"]
        PX["Prices<br/>Yahoo · Tiingo"]
        ALT["FINRA short data<br/>FRED macro"]
    end
    subgraph DATA["Point-in-time data layer"]
        SM["Security master<br/>stable security IDs"]
        UNI["Universe and<br/>benchmark weights"]
        FUND["Fundamentals"]
        RET["Returns"]
    end
    subgraph RES["Research"]
        FAC["40+ factors"]
        MOD["11 research models"]
        ALPHA["Alpha composite"]
    end
    RISK["Barra risk model<br/>K = 38"]
    subgraph PORT["Portfolio"]
        OPT["CVXPY optimiser"]
        BT["Walk-forward backtest"]
        LIVE["Live book"]
    end
    DASH["Dashboard and reports"]

    EDGAR --> FUND & UNI
    ISH --> UNI
    PX --> RET
    ALT --> FAC
    SM --- UNI & FUND & RET
    FUND & RET & UNI --> FAC --> MOD --> ALPHA
    MOD --> RISK
    RET --> RISK
    RISK --> ALPHA
    ALPHA & RISK --> OPT --> BT & LIVE
    OPT --> DASH
    BT --> DASH
```

---

## Engineering highlights

### 1. Point-in-time fundamentals from raw filings

**Problem.** 10-Qs report Q2 and Q3 year-to-date, there is no Q4 filing, and companies restate figures in later filings. Naive parsing double-counts quarters and quietly uses restated numbers that weren't known at the time.

**Approach.** Statements are parsed straight from XBRL. Year-to-date figures are split into discrete quarters *before* Q4 is derived as FY − Q1 − Q2 − Q3, and the order matters. Trailing-twelve-month (LTM) values need enough real quarters, otherwise they are left missing rather than being a partial sum. A figure only becomes usable once its original filing was accepted on or before the snapshot date; later restatements never overwrite history.

```mermaid
flowchart LR
    Q1["10-Q Q1"] --> YTD
    Q2["10-Q Q2 (YTD)"] --> YTD
    Q3["10-Q Q3 (YTD)"] --> YTD
    YTD["YTD decomposition<br/>→ discrete Q1–Q3"] --> Q4
    FY["10-K FY"] --> Q4["Q4 = FY − Q1 − Q2 − Q3<br/>(quarters must pre-date the 10-K)"]
    Q4 --> LTM["LTM build<br/>completeness guard"]
    LTM --> PIT{"original filing<br/>accepted ≤ snapshot?"}
    PIT -- yes --> USE["usable in snapshot"]
    PIT -- no --> WAIT["not yet known"]
```

### 2. A security master: one identity per security

**Problem.** Over years of history, securities change ISIN (re-domiciles), ticker (rebrands), share structure (class conversions) and corporate form (mergers). Keyed on ISIN or ticker, fundamentals get stranded under an old identifier, return series break, and a backtest silently gives held names a 0% return.

**Approach.** Every analytical table is keyed on a stable internal security ID (`sid`). External identifiers carry effective dates, so an ISIN or ticker resolves to the right security *as of* a date. Corporate actions are explicit, dated, reviewed records, never heuristics. Writers validate identity on every write and fail loudly on an unknown security.

```mermaid
flowchart LR
    I1["ISIN (old)<br/>valid → 2024-06"] --> SID
    I2["ISIN (new, re-domiciled)<br/>valid 2024-06 →"] --> SID
    T1["Ticker BK → BNY"] --> SID
    SID(["sid 1234"]) --> F["fundamentals"] & R["returns"] & X["factors · risk · optimiser"]
    CA["Share class A / C<br/>separate sids + dated conversion"] -.-> X
```

### 3. Point-in-time universe and benchmark weights

**Problem.** Index holdings from fund filings (N-PORT) are published about 60 days after quarter-end. Using them as-is means every historical benchmark is a stale picture. Some benchmarks (capped indexes) have no tradeable ETF at all.

**Approach.** As-filed weights are kept unchanged, then drifted forward to each snapshot date by each constituent's realised return and renormalised. Recent periods use archived weekly iShares holdings. Capped benchmarks are built with a deterministic water-fill (issuer, sector and industry caps). Their return series is the real parent ETF plus the capping tilt, which cancels the reconstruction bias. Replicating the S&P 500 from stored weights went from **2.4% to 1.1% tracking error**.

```mermaid
flowchart LR
    NP["N-PORT filing<br/>quarter-end weights<br/>(published ~60d later)"] --> DR["drift by realised<br/>returns → snapshot date"]
    ISH["weekly iShares<br/>holdings"] --> FORM
    DR --> FORM["formation weights<br/>on snapshot date"]
    FORM --> CAP["water-fill caps<br/>issuer · sector · industry"]
    CAP --> BM["capped benchmark<br/>= parent ETF + capping tilt"]
```

### 4. In-house industry classification

**Problem.** Vendor industry classifications are licensed, can be revised after the fact, and don't map cleanly onto how the risk model should group businesses.

**Approach.** A vendor-free taxonomy is fitted from each company's own filings (10-K business description, or prospectus for new listings) and financial profile. A model proposes a group, a human review accepts it, and the result goes into a dated register with the same validity and availability rules as every other attribute. Taxonomy versions are frozen, and history is never rewritten. The labels drive the risk model's 25 industry factors and the optimiser's industry limits.

```mermaid
flowchart LR
    TXT["10-K / prospectus text<br/>+ financial profile"] --> M["classifier<br/>proposes group"]
    M --> REV{"human review"}
    REV -- accepted --> REG["dated register<br/>valid_from · available_from"]
    REV -- held --> UNC["unclassified<br/>not investable"]
    REG --> RISK["Barra industry factors"] & OPT["optimiser industry limits"]
```

### 5. Risk model and alpha built in a dependency-safe order

**Problem.** One alpha leg (stock-level factor momentum) is built from the risk model's own factor returns. Done naively, that is circular or leaks the snapshot day into the signal.

**Approach.** The risk model is estimated first. Factor momentum uses factor returns strictly before the snapshot date, and the final alpha composite is assembled only after that. Factor momentum is never itself a risk factor, which keeps the model non-circular.

```mermaid
flowchart LR
    MOD["base models"] --> REG["daily cross-sectional WLS<br/>(Barra regression)"]
    REG --> FR["factor returns"]
    FR -- "strictly before snapshot" --> FM["stock factor momentum"]
    MOD --> A["Alpha composite"]
    FM --> A
    REG --> COV["factor covariance + VRA"]
    A & COV --> OPT["optimiser"]
```

### 6. A safe way for AI assistants to use the data (MCP server)

**Problem.** An AI assistant with raw database access writes SQL that looks right but breaks the rules above. It joins on tickers, uses today's industry label for a past date, or reads a filing before it was published. It could also change data by accident.

**Approach.** A small server built on MCP (Model Context Protocol, the standard way AI assistants such as Claude connect to tools and data) gives assistants read-only access to the research databases.
- **Tools that follow the data rules.** An assistant can look up a security (it lists candidates and never guesses when a name is ambiguous), then get its attributes, factor scores, risk exposures and returns *as of a date*. These tools reuse the platform's own point-in-time readers, so the assistant can't get the dating wrong.
- **SQL with guard rails for open questions.** Every column's meaning, units and point-in-time rule sit alongside the schema, and the design docs can be read section by section.
- **Read-only, enforced in layers.** Connections open read-only, and an SQLite authoriser rejects anything that isn't a read. Each call has a time limit and row and size caps, so one careless query can't flood the conversation.

The thematic research pages in the showcase are built this way: Claude Code asks the server for each basket's signals, risk and fundamentals, then writes the narrative.

```mermaid
flowchart LR
    AI["AI assistant<br/>(e.g. Claude Code)"] --> MCP["MCP server<br/>read-only, time-limited"]
    MCP --> SEM["point-in-time tools<br/>security · scores · risk · returns"]
    MCP --> SQL["guarded SQL<br/>+ column meanings"]
    SEM & SQL --> DB["research databases"]
```

**Other guards:**
- Market caps stay consistent through stock splits: point-in-time share counts are restated onto the price basis.
- A rebranded ticker is re-resolved, but only after the new symbol is shown to print live quotes.
- Unadjusted splits and mid-session price bars fail the price update.
- Banks and REITs get sector-native factors instead of generic ratios that don't apply to them.

---

## Signals, risk and portfolio construction

**Factors (40+)** are computed per stock per snapshot, cross-sectionally winsorised and z-scored, and stored unsigned. Direction is applied only when models are scored.

| Family | Examples |
|---|---|
| Quality / profitability | ROIC, margins, accruals, earnings stability, Altman Z, interest coverage |
| Value | earnings, FCF, sales and book yields, EV/EBITDA |
| Growth | 3–5-year OLS trend slopes, robust to depressed base years |
| Price-based | 12M/6M momentum, reversal, realised volatility, liquidity |
| Short interest | days to cover, short-volume ratio |
| Sector-native | banks: NIM, efficiency ratio, credit cost, tangible book; REITs: FFO measures |

**Models.** Factors are blended into 11 research models: Profitability, Balance Sheet Quality, Value, Growth, Momentum, Size, Low Volatility, Liquidity, Short Interest, Long- and Short-term Reversal. A name with thin factor coverage is shrunk towards neutral rather than scored on a partial slice. A score that partly restates another is neutralised first: short interest is measured net of size and liquidity. An **Alpha** composite combines the models plus stock-level factor momentum.

**Barra risk model.** **Σ = X F X′ + Δ**, with K = 38 factors: market, 25 in-house industry groups, beta, and the base models as style factors. It uses a daily constrained √mcap-WLS regression that counts an issuer once however many share classes it lists, two-half-life EWMA covariance with Newey–West, spectral flooring, and a volatility-regime adjustment on both F and Δ. See [docs/RISK_MODEL.md](docs/RISK_MODEL.md).

**Optimiser.** CVXPY, config-driven:
- **Objectives:** maximise alpha (benchmark-relative, with an optional risk-aversion term), maximum Sharpe (Charnes–Cooper) or minimum variance.
- **Constraints:** tracking-error and portfolio-volatility caps; stock, sector, industry and issuer limits; cardinality and minimum holding size (MOSEK mixed-integer); market-neutral long/short.
- **Keeping it solvable:** limiting the number of names makes the problem mixed-integer. [docs/OPTIMIZER.md](docs/OPTIMIZER.md) explains in plain English how the formulation keeps it tractable, and what is given up.

**Attribution.** Active return is explained two ways, by risk-model factor and by sector (Brinson-Fachler), linked so the parts add up exactly to the compounded result, with anything unexplained shown.

---

## Code tour

`create_barra.py` and `create_models.py` match the current private code. The others are snapshots from 1 November 2026.

| File | What to look at |
|---|---|
| [`pipeline/create_barra.py`](pipeline/create_barra.py) | Factor risk model: constrained cross-sectional regression with issuer-level weights, EWMA/Newey–West covariance, VRA, stock factor momentum |
| [`pipeline/create_factors.py`](pipeline/create_factors.py) | Point-in-time factor construction: YTD → Q4 derivation, LTM guards, growth trend slopes, sector-native factors |
| [`pipeline/create_models.py`](pipeline/create_models.py) | Factor-to-model aggregation, coverage shrinkage, score neutralisation, weights dated by when they took effect |
| [`optimize_portfolio.py`](optimize_portfolio.py) | CVXPY formulations: stacked-factor risk, tracking-error and cardinality constraints, long/short |
| [`backtest.py`](backtest.py) | Point-in-time walk-forward engine: holding periods, corporate-action-aware returns |
| [`tests/test_factor_math.py`](tests/test_factor_math.py) | A sample of the test suite: Q4 derivation, YTD decomposition, z-score edge cases |

---

## Dashboard

A Streamlit dashboard sits on top of the databases:
- single-stock deep dives;
- an opportunities scanner;
- the backtester;
- the portfolio optimiser and risk explorer;
- data-quality monitoring;
- macro signals.

<a href="https://thequantfather.github.io/quant-systematic-equity/reports/dashboard.html"><img src="assets/dashboard/company-returns.png" width="49%" alt="Company returns against industry, sub-industry and index"></a> <a href="https://thequantfather.github.io/quant-systematic-equity/reports/dashboard.html"><img src="assets/dashboard/portfolio-optimiser.png" width="49%" alt="Optimiser sector bets against the benchmark, inside a 2% band"></a>

[More screenshots](https://thequantfather.github.io/quant-systematic-equity/reports/dashboard.html)

---

*For educational and research purposes only. Not investment advice.*
