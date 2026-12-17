# Risk Model

A plain-language guide to how risk is estimated in this system, why it's built
that way, and where it sits in the overall process.

---

## 1. What the risk model is for

Alpha tells you *which stocks you like*. The risk model tells you *how much they
can move, and how they move together*. The optimizer needs both: it maximises
expected return while keeping portfolio risk under control. Without a risk model
you'd happily load up on ten names that all crash together.

Concretely, the risk model produces a **covariance matrix** — a big table of how
every stock co-moves with every other stock. The optimizer uses it to:

- cap total portfolio volatility,
- limit how far the portfolio drifts from its benchmark ("active risk"),
- avoid stacking up correlated bets.

The system uses a single risk model, the **Barra factor model**, stored in
**`risk.db`**. The optimizer requires Barra coverage for every investable name.

---

## 2. Barra factor model

**Idea:** instead of estimating every pairwise correlation directly, explain each
stock's return as exposure to a handful of **common factors** plus a stock-specific
piece. Stocks move together because they share factor exposures (same sector, both
"value", both high-momentum, etc.).

This is the classic Barra structure:

```
   Σ  =  X · F · Xᵀ  +  Δ
   │      │   │   │      │
   │      │   │   │      └─ Δ: stock-specific ("idiosyncratic") risk, a diagonal
   │      │   │   └──────── Xᵀ: exposures, transposed
   │      │   └──────────── F:  factor covariance (how the factors co-move)
   │      └──────────────── X:  exposures (how much each stock loads on each factor)
   └─────────────────────── Σ:  the full stock covariance matrix
```

The win: instead of ~1000×1000 noisy correlations, you estimate a small `K×K`
factor covariance plus one number per stock. Far more stable, and **interpretable**
— you can decompose any portfolio's risk into "how much is sector bets vs style
bets vs stock-picking."

### The factor layout

The factor set is `[ market | sectors | beta | style/alpha models ]`.
Sectors can be the in-house industry groups or vendor GICS sectors, so K = 2 + sectors +
tagged models: currently 1 + 25 + 1 + 11 = 38. Changing the layout means rebuilding the whole
history; snapshots with different layouts are never mixed.

| Block | Count | What |
|-------|-------|------|
| **Market** | 1 | A column of 1s — captures the whole-universe move so sectors become *deviations* from market |
| **Sectors** | one per group | In-house industry-group or GICS-sector 0/1 dummies |
| **Beta** | 1 | Rolling **60-day** market beta of each stock |
| **Style/alpha models** | one per tagged model | Base alpha models tagged `barra_risk_factor`, e.g. Profitability, Value, Momentum, Size, Liquidity, Short Interest |

The style factors are exactly the base alpha models from `models.db` — their
cross-sectional z-scores *are* the Barra exposures. This is deliberate: the risk
model speaks the same language as the alpha model, so the optimizer can reason
about return and risk on the same axes.

The factor list, order, and orthogonalisation rules are **not hardcoded** — they're
read from versioned reference data through one function, the single source of truth.

### A few important design choices

- **Orthogonalisation:** some factors are residualised against others so they
  measure something *distinct*. In Barra, Liquidity is made ⊥
  Size (otherwise it's just size in disguise), per snapshot, then re-standardised.
  Short Interest is neutralised earlier, when models are built:
  days-to-cover divides by trading volume, so its raw score partly restates Size and
  Liquidity. The residual on both is rescaled to the model's own mean and spread, so
  alpha, z-scores and Barra all use the same neutral score.
- **Market + sectors are collinear** (the industry/sector dummies sum to the market
  column). We resolve this with a **cap-weighted sum-to-zero constraint** on the
  sectors: the big market move lands in the market factor, and each sector factor
  becomes a pure "this sector vs the market" tilt.
- **Cap weighting (√mktcap):** the daily regressions are weighted by the square
  root of market cap — large, liquid names anchor the factor estimates. This is the
  canonical Barra USE4 convention. Market cap (LMC) is the issuer's total on each of
  its listed share classes; its √cap weight and its share of the sector cap constraint
  are split evenly across the issuer's SIDs in the day's regression,
  so GOOG/GOOGL-style issuers count once. Size and yields keep the issuer cap per SID.

---

## 3. How Barra is estimated (the pipeline)

For every trading day we run one **cross-sectional regression**:

> *"Given each stock's factor exposures, what factor returns best explain today's
> actual stock returns?"*

`r = X·f + ε`, solved by **constrained weighted least squares** (weights = √mktcap,
constraint = sectors sum to zero). The outputs:

- **`f`** — that day's factor returns (stored permanently),
- **`ε`** — the leftover stock-specific return (its variance becomes Δ).

Daily stock returns are clipped at ±`BARRA_RETURN_CLIP` before Barra estimation. This is a
risk-estimation guardrail: raw return data can contain split, delisting, or
stale-price artifacts, and one bad print should not reset factor covariance, beta,
VRA, or idiosyncratic variance.

We do this for the whole history, building a long daily time series of factor
returns. From that we build the two pieces of the model:

### Factor covariance `F` — two half-lives

Variances and correlations change at different speeds, so they get different memory:

| Piece | Half-life (lookback) | Extras | Why |
|-------|---------------------|--------|-----|
| **Variances** (diagonal) | `HL_FACTOR_VAR` (EWMA) | + Newey-West, `NW_LAGS` lags | Vol regimes change fast; react quickly. NW corrects daily autocorrelation. |
| **Correlations** (off-diagonal) | `HL_FACTOR_CORR` (EWMA), longer than variances | none | Correlations are more stable; a short window would make them whip around in a vol spike. |

(EWMA = exponentially-weighted, so recent days matter more. A half-life of h days means a
day h days ago carries half the weight of today.) The two are reassembled into one
matrix and then **spectral-floored** (tiny/negative eigenvalues bumped up) to keep
it a valid, positive-definite covariance. Finally annualised (× 252).

### Idiosyncratic variance `Δ` — per stock

Each stock's own risk = EWMA of its squared residuals (half-life `HL_IDIO`),
annualised, then **Bayesian-shrunk** by `SHRINK_IDIO` toward the cross-sectional average (so a
stock with little data doesn't get a wild estimate).

Names with market data but no fundamental constituents are still carried through
the factor/model/Barra chain using price-only factors such as momentum, low-vol,
liquidity, reversals, short-interest and any other market-data factors available.
The model layer already shrinks sparse scores by valid/applicable factor coverage,
so these names do not receive full-conviction fundamental style exposure. If a
newly covered name has factor exposure but no residual history yet, Barra stores
the snapshot median `Delta` for that name until residuals accumulate.

At optimizer load time, Barra requires factor-exposure coverage for every
investable name after SID identity and reviewed corporate actions are resolved.
If any name would otherwise enter with zero market/sector/style exposure, optimization is aborted. If a name
has factor exposures but is missing idiosyncratic variance, the loader uses the
snapshot median `Δ` rather than a hardcoded low-risk default.

---

## 4. VRA — Volatility Regime Adjustment

**The problem:** EWMA models react to vol *with a lag*. When markets suddenly get
violent (March 2020), the model under-predicts risk for a few weeks until the new
data filters in. When markets calm down, it over-predicts.

**The fix:** VRA is a fast correction that asks *"lately, have realised moves been
bigger or smaller than the model predicted?"* and scales the model up or down to
match. We compute **two** scalars over the last `VRA_WINDOW` trading days:

- **B²_factor** — were the *factors* more volatile than `F` predicted? → scales `F`.
- **B²_specific** — were the *stock-specific* moves bigger than `Δ` predicted? → scales `Δ`.

Each is a "bias statistic": the average of squared standardised moves
(`(actual / predicted)²`). A value of **1.0 means the model was spot-on**; >1 means
it under-predicted risk (scale up), <1 means over-predicted (scale down).

Both are **clipped to [`VRA_MIN`, `VRA_MAX`]** so the adjustment stays bounded. In normal conditions they sit around **0.8–1.2** — if
they're pinned at a clip, something's off (a regime break or sparse factor coverage at that
snapshot) and it's worth investigating.

---

## 5. Lookback summary (one place)

Values are named constants in the private configuration.

| Quantity | Setting |
|----------|---------|
| Return clip | `BARRA_RETURN_CLIP` |
| Market beta | 60-day rolling (`beta_60d`) |
| Factor variances | `HL_FACTOR_VAR` half-life (+ `NW_LAGS` Newey-West lags) |
| Factor correlations | `HL_FACTOR_CORR` half-life |
| Idiosyncratic variance | `HL_IDIO` half-life (+ `SHRINK_IDIO` shrink) |
| VRA window and clip | `VRA_WINDOW`; [`VRA_MIN`, `VRA_MAX`] |
| Eigenvalue floor | `EIGENFLOOR` |

---

## 6. Point-in-time discipline (avoiding look-ahead)

A backtest is worthless if it secretly uses tomorrow's information. Two guards:

1. **Universe membership is point-in-time.** Each day's regression includes only
   the stocks that were *actually in the Russell 1000 / S&P 500 on that day*, read
   from `universe_snapshots` (historical N-PORT and archived iShares formations).
   Using today's index would
   bake in survivorship bias (losers already removed) and inclusion bias (winners
   added retroactively). The market-beta proxy uses this PIT universe too.
   For dates before the first membership snapshot the code falls back to that
   first one, a mild look-ahead that it logs.

2. **Snapshots use only strictly-earlier data.** When building the risk model *as
   of* a date, every input must come from **before** that date (`< snap_ts`) — the
   same-day return is never used. This holds in historical backfills too, so every
   snapshot is built the same honest way.

---

## 7. How it fits the overall process

```
constituents.db ─▶ factors.db ─▶ models.db ─┐
   (fundamentals)   (factors)     (models)   │
                                             ├─▶  risk.db  ─▶  optimizer  ─▶  portfolio
returns.db ──────────────────────────────────┘   (Barra)       (CVXPY)
   (daily prices/returns)
```

The risk model is the **last build step before optimisation**. The daily/periodic
run order is:

```
create_factors  →  create_models  →  create_barra
```

`create_barra` builds the factor model and must run *after* factors and models,
because Barra exposures **are** the model z-scores.

In the optimizer the Barra model plugs in as a stacked matrix built from the
Cholesky factor of `F`: `L_barra = vstack([L_F.T @ X.T, diag(√δ)]).T`. The optimizer uses
`‖Lᵀw‖²` for portfolio variance, active-risk limits, and vol targets.

---

## 8. Performance attribution

The same factor model explains results after the fact. Two views, never added together
because sector effects appear in both:

- **Factor attribution:** each day, active exposure × factor return gives every factor's
  contribution; what is left is stock-specific. Blocks are market, sector and style.
- **Brinson-Fachler by sector:** allocation (over- or underweighting a group), selection
  (picks within it) and the interaction between them.

Daily effects are linked with **Carino** scaling, so they add up exactly to the compounded
active return. Every report shows the full reconciliation: effects, trading costs, the gap
between the rebuilt and official benchmark, and anything unexplained. The
[Core Active backtest](https://thequantfather.github.io/quant-systematic-equity/reports/core_active_backtest.html)
shows both views.

---

## 9. Quick talking points

- **Barra = `XFXᵀ + Δ`** — common factor risk + stock-specific risk. Far more stable
  and interpretable than 1000×1000 raw correlations.
- **Risk and alpha share factors** — the style factors in Barra *are* the alpha
  models, so risk and return live on the same axes.
- **Different half-lives for different things** — fast for variances, slow
  for correlations, because they move at different speeds.
- **VRA** keeps the model honest in fast-moving markets by scaling to recently
  realised volatility, clipped so it can't overreact.
- **Point-in-time by design** — PIT index membership (from the first snapshot on) and
  earlier-only data — so backtests don't cheat.
