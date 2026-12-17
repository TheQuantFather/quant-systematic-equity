#!/usr/bin/env python3
"""
create_barra.py — Barra-equivalent factor risk model.

Factor structure  [market | sectors | beta | models]:
  Market (1):        Intercept column of 1s. Captures the universe-wide premium
                     so sector factors become pure deviations from market.
  Sector (11):       All GICS sectors as dummies. Cap-weighted sum-to-zero
                     constraint resolves rank deficiency vs the market column.
  Beta (1):          beta_60d — rolling 60-day market beta (computed daily from
                     returns.db vs the PIT R1000 market proxy).
  Models (N):        The base models tagged barra_risk_factor=TRUE in
                     the models reference (e.g. Profitability, Value, Growth,
                     Momentum, Size, Low Vol, Liquidity, LT/ST Reversal), in
                     barra_order. Exposures = models.db cross-sectional z-scores
                     (direction-applied), with Barra-style orthogonalisation per
                     barra_ortho_against (e.g. Liquidity ⊥ Size). The factor set,
                     order and ortho rules come from utils.get_barra_layout() — the
                     single source of truth shared with the risk pages.

Estimation pipeline:
  1. Daily constrained WLS cross-sectional regression: r_t = X_t f_t + ε_t
     subject to Σ_s w_s_cap · f_sector_s = 0 (cap-weighted sectors sum to 0).
     WLS weights = √mktcap from raw LMC factor value (canonical Barra USE4).
  2. Factor covariance F: two half-lives.
       Variances (diag):    EWMA hl=90d + Newey-West (5 lags)
       Correlations (off):  EWMA hl=240d (no NW — correlations are more stable)
       Reassemble:          F = D^½ R D^½, then spectral floor.
  3. Idio variance Δ:  EWMA (hl=60d) + Bayesian shrinkage (10% toward cross-mean).
  4. VRA (two scalars, each clipped to [0.5, 2.0]):
       B²_factor   = mean over k, last 60d of (f_t^k / σ̂_k)²  → scales F
       B²_specific = mean over i, last 60d of (ε_t^i / σ̂_i)² → scales Δ

Optimizer integration (optimize_portfolio.py):
  Stacked-L: L_barra = vstack([L_F.T @ X.T, diag(√δ)]).T (shape N×(K+N))
  Drop-in L in  cp.norm(L_barra.T @ w, 2).

Output  data/risk.db (Barra tables):
  factor_returns     trade_date  × factor_id × factor_return  (all trading days)
  factor_covariance  snapshot_date × K×K blob
  idiosyncratic_vars snapshot_date × security_id × idio_var
  factor_exposures   snapshot_date × security_id × factor_id × exposure

Update frequency:
  Estimation requires daily returns (stored permanently in factor_returns).
  Historical snapshots align with factors/models quarterly dates.
  Run weekly (no-arg or --date) for current-period portfolio construction.

Usage:
  python create_barra.py --backfill          # all 28 quarterly snapshot dates
  python create_barra.py --date 2026-05-01   # single snapshot for given date
  python create_barra.py                     # snapshot for most-recent Friday
"""

import argparse
import json
import sqlite3
import sys
import zlib
from bisect import bisect_right
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import references

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classification.register import UNCLASSIFIED, BusinessLabels
from config import (
    BARRA_RETURN_CLIP,
    EIGENFLOOR,
    FACTORS_DB,
    HL_FACTOR_CORR,
    HL_FACTOR_VAR,
    HL_IDIO,
    MIN_STOCKS,
    MODELS_DB,
    NW_LAGS,
    RETURNS_DB,
    RISK_DB,
    SHRINK_IDIO,
    UNIVERSE_DB,
    VRA_MAX,
    VRA_MIN,
    VRA_WINDOW,
)
from pipeline.security_storage import ensure_analytical_schema, write_research_rows
from securities.attributes import utc_today
from securities.data import metadata_by_sid, returns_by_sid
from utils import (
    get_barra_layout,
    get_computed_snapshot_dates,
    get_db,
    get_logger,
    winsorized_zscore,
)

log = get_logger("create_barra")
PIT_MEMBERSHIP_INDEXES = ("russell_1000", "sp500")

# ---------------------------------------------------------------------------
# Barra factor layout
# ---------------------------------------------------------------------------
# Single source of truth: utils.get_barra_layout() reads the Barra risk-factor
# tags from the models reference (barra_risk_factor / barra_order /
# barra_ortho_against). Layout: [market | sectors | beta | models].
_LAYOUT = get_barra_layout()
FACTOR_NAMES = _LAYOUT["factor_names"]  # ordered K-length id vector
MODEL_FACTORS = _LAYOUT["model_factors"]  # [(model_id, name, ortho_against), ...]
MODEL_IDS = [mid for mid, _, _ in MODEL_FACTORS]
K = len(FACTOR_NAMES)
# GICS sectors, or in-house industry groups when CLASSIFICATION_SOURCE='inhouse'.
SECTORS = _LAYOUT["sectors"]

# Column-index anchors derived from the layout (no positional hardcoding).
_ANCHORS = _LAYOUT["anchors"]
MARKET_IDX = _ANCHORS["market_idx"]
SECTOR_START = _ANCHORS["sector_start"]
SECTOR_END = _ANCHORS["sector_end"]
BETA_IDX = _ANCHORS["beta_idx"]
MODEL_START = _ANCHORS["model_start"]

# Raw log-market-cap factor — the only non-model input: it supplies the WLS
# weights (√mktcap, canonical Barra USE4) and the sector cap-weighted sum-to-zero
# constraint. Structural, not a risk factor, so it is referenced by id directly.
LMC_FACTOR_ID = "LMC11234"

# ---------------------------------------------------------------------------
# Factor-momentum analysis signal (ANALYSIS-ONLY — see
# _compute_and_save_factor_momentum). Written to models.db as FM_MODEL_ID; it is
# NOT a Barra risk factor and NOT an ALP001 leg, so it never touches the K-factor
# risk model or portfolio construction. Its the models reference row is tagged
# barra_risk_factor=False and Factors=EXTERNAL (create_models skips it).
FM_MODEL_ID = "FMOM001"
FM_EXCLUDE = {"MOM001"}  # drop stock momentum to avoid double-count
FM_STYLE = [m for m in MODEL_IDS if m not in FM_EXCLUDE]  # derived from the layout
FM_W6, FM_W12 = 126, 252  # trailing windows (trading days)

# FMOM001 is now a LIVE leg of the ALP001 alpha composite. ALP001 must be finalised
# here (not in create_models) because the FM leg needs the Barra factor returns this
# run just persisted. FM has no base-scale model_value (its model_value is a raw
# exposure·return dot-product), so it enters the composite scaled to FM_SCALE_REF's
# per-date model_value dispersion — FM is funded out of that leg's weight, so matching
# its dispersion makes the stated 0.10 weight the effective tilt.
ALPHA_COMPOSITE_ID = "ALP001"
FM_SCALE_REF = "MOM001"


# Snapshot dates from the single source of truth (universe.db snapshot_schedule,
# factors-computed only). Shared via utils.
_get_snapshot_dates = get_computed_snapshot_dates

_SECTOR_IDX = {s: i for i, s in enumerate(SECTORS)}


# ── DB schema ──────────────────────────────────────────────────────────────────


def _init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(RISK_DB))
    try:
        ensure_analytical_schema(
            conn, "factor_returns", "factor_covariance", "idiosyncratic_vars", "factor_exposures"
        )
    except BaseException:
        conn.close()
        raise
    conn.commit()
    return conn


# ── Data loading ───────────────────────────────────────────────────────────────


def _load_returns_wide() -> pd.DataFrame:
    with get_db(RETURNS_DB) as conn, get_db(UNIVERSE_DB) as master:
        df = returns_by_sid(conn, master)
    df["date"] = pd.to_datetime(df["date"])
    df["total_return"] = pd.to_numeric(df["total_return"], errors="coerce")
    if BARRA_RETURN_CLIP is not None and BARRA_RETURN_CLIP > 0:
        df["total_return"] = df["total_return"].clip(-BARRA_RETURN_CLIP, BARRA_RETURN_CLIP)
    return df.pivot(index="date", columns="sid", values="total_return").sort_index()


_MKTCAP_KEY = "__mktcap__"  # reserved per-isin key carrying raw market cap
_ISSUER_KEY = "__issuer__"  # reserved per-isin key: the SID's issuer (security_master)


def _load_factor_snapshots() -> dict:
    """
    Returns {snapshot_date_str: {isin: {model_id: z_exposure, _MKTCAP_KEY: cap}}}.

    Model factor exposures are the cross-sectional z-scores from models.db
    (models.model_value_z), which already carry direction and standardisation.
    Models tagged with ``barra_ortho_against`` are residualised on their target
    model within each snapshot and re-standardised (Barra-style orthogonalisation,
    e.g. Liquidity ⊥ Size). Raw market cap (from the LMC factor in factors.db)
    is carried separately for the √mktcap WLS weights and sector constraint, with
    the SID's issuer so an issuer listed in several share classes is weighted once.
    """
    placeholders = ",".join("?" * len(MODEL_IDS))
    with get_db(MODELS_DB) as conn:
        mdf = pd.read_sql_query(
            f"SELECT data_date, sid AS security_id, model_id, model_value_z "
            f"FROM models WHERE model_id IN ({placeholders})",
            conn,
            params=MODEL_IDS,
        )
    with get_db(FACTORS_DB) as conn:
        cap = pd.read_sql_query(
            "SELECT data_date, sid AS security_id, factor_value FROM factors WHERE factor_id = ?",
            conn,
            params=[LMC_FACTOR_ID],
        )
        blanked = pd.DataFrame(columns=["data_date", "sid"])
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='factor_corporate_actions'"
        ).fetchone():
            blanked = pd.read_sql_query(
                "SELECT data_date,sid FROM factor_corporate_actions WHERE "
                "instr(reason,'sec_acquisition')>0 OR index_cap_flag=1",
                conn,
            )

    with get_db(UNIVERSE_DB, read_only=True) as conn:
        issuer_of = dict(conn.execute("SELECT security_id, issuer_id FROM security_master"))
    ortho = {mid: target for mid, _, target in MODEL_FACTORS if target}
    caps = {
        str(day): dict(zip(frame.security_id, frame.factor_value))
        for day, frame in cap.dropna(subset="factor_value").groupby("data_date")
    }
    withhold = blanked.groupby("data_date")["sid"].agg(list).to_dict()
    model_groups = {str(day): frame for day, frame in mdf.groupby("data_date")}
    size_models = {mid for mid, name, _ in MODEL_FACTORS if name == "Size"}
    last_good: dict[int, tuple[float, dict[str, float]]] = {}
    missing_prior = 0
    snapshots: dict = {}
    for day in sorted(model_groups.keys() | caps.keys() | withhold.keys()):
        group = model_groups.get(day)
        wide = (
            group.pivot(index="security_id", columns="model_id", values="model_value_z")
            if group is not None
            else pd.DataFrame()
        )
        effective_caps = dict(caps.get(day, {}))
        for sid, value in effective_caps.items():
            size = {
                mid: float(wide.at[sid, mid])
                for mid in size_models
                if sid in wide.index and mid in wide.columns and pd.notna(wide.at[sid, mid])
            }
            last_good[sid] = (float(value), size)
        # Supply the carried size before residualising Liquidity and any other
        # model that uses Size. Only the risk matrix uses these carried values.
        for sid in withhold.get(day, ()):
            previous = last_good.get(sid)
            if previous is None:
                missing_prior += 1
                continue
            effective_caps[sid], size = previous
            for mid, value in size.items():
                wide.at[sid, mid] = value

        for mid, target in ortho.items():
            if mid in wide.columns and target in wide.columns:
                pair = wide[[mid, target]].dropna()
                if len(pair) > 30:
                    x = pair[target].values
                    y = pair[mid].values
                    beta = np.cov(x, y, ddof=0)[0, 1] / np.var(x)
                    residual = y - beta * x
                    sd = residual.std(ddof=0)
                    if sd > 0:
                        wide.loc[pair.index, mid] = (residual - residual.mean()) / sd

        snapshot = {
            sid: {mid: float(v) for mid, v in row.items() if pd.notna(v)}
            for sid, row in wide.iterrows()
        }
        for sid, value in effective_caps.items():
            entry = snapshot.setdefault(sid, {})
            entry[_MKTCAP_KEY] = float(value)
            if sid in issuer_of:
                entry[_ISSUER_KEY] = issuer_of[sid]
        snapshots[day] = snapshot
    if missing_prior:
        log.warning("%d cap exclusions have no earlier cap for Barra", missing_prior)
    return snapshots


def _load_pit_membership() -> tuple[list[pd.Timestamp], dict[pd.Timestamp, set[str]]]:
    """
    Load Point-In-Time factor-universe membership from universe_snapshots.

    Returns:
      pit_snap_dates: sorted list of snapshot pd.Timestamps
      pit_membership: {snap_date_ts: set of ISINs in the factor universe}

    Why: the daily cross-sectional regression should include only stocks that
    were *actually investable* at trade date t, not today's members. Using
    today's `companies` table introduces survivorship bias (dropped names
    excluded everywhere) and inclusion bias (later-added names retroactively
    appearing in earlier regressions). The fix uses N-PORT-backed PIT holdings
    from `universe_snapshots`.
    """
    placeholders = ",".join("?" * len(PIT_MEMBERSHIP_INDEXES))
    with get_db(UNIVERSE_DB) as conn:
        df = pd.read_sql_query(
            "SELECT snapshot_date, sid FROM universe_snapshots "
            f"WHERE index_name IN ({placeholders}) "
            "ORDER BY snapshot_date",
            conn,
            params=PIT_MEMBERSHIP_INDEXES,
        )
    if df.empty:
        raise RuntimeError(
            "No PIT factor-universe membership in universe.db (universe_snapshots empty). "
            "Run create_universe.py --rebuild-snapshots first."
        )
    pit: dict[pd.Timestamp, set[str]] = {}
    for d, grp in df.groupby("snapshot_date"):
        pit[pd.Timestamp(d)] = set(grp["sid"])
    return sorted(pit.keys()), pit


def _pit_lookup(pit_snap_dates: list[pd.Timestamp]):
    """
    Build a fast `td → effective PIT snapshot date` lookup.
    Uses the latest snapshot ≤ td. Falls back to the earliest if td precedes all
    (mild look-ahead for pre-2021 dates, bounded and logged in main()).
    """
    arr = pd.DatetimeIndex(pit_snap_dates)

    def lookup(td: pd.Timestamp) -> pd.Timestamp:
        idx = arr.searchsorted(td, side="right") - 1
        return pit_snap_dates[max(int(idx), 0)]

    return lookup


def _load_universe(*, as_of: str | None = None) -> dict:
    """Return SID sectors in the supported GICS taxonomy, without filling gaps.

    In-house mode returns industry groups; unresolved/missing SIDs are UNCLASSIFIED
    (no sector dummy) rather than a gap.
    """
    with get_db(UNIVERSE_DB, read_only=True) as conn:
        df = metadata_by_sid(conn, as_of=as_of)
    if BusinessLabels.enabled():
        labels = BusinessLabels().labels(as_of or utc_today(), df["sid"])
        return dict(zip(labels["sid"], labels["industry_group"]))
    valid = df["gics_sector"].isin(SECTORS)
    if as_of is not None and not valid.all():
        log.warning("%s: %d SIDs have missing/invalid PIT GICS sectors", as_of, int((~valid).sum()))
    return dict(zip(df.loc[valid, "sid"], df.loc[valid, "gics_sector"]))


def _require_sector_coverage(day: str, required: set, sectors: dict) -> None:
    """Reject missing or unsupported sectors before calculations can drop names."""
    valid = {*SECTORS, UNCLASSIFIED} if BusinessLabels.enabled() else set(SECTORS)
    missing = {
        sid
        for sid in required
        if not isinstance(sectors.get(sid), str) or sectors[sid] not in valid
    }
    if missing:
        raise ValueError(
            f"{day}: missing dated GICS sectors for {len(missing)} modeled members "
            f"(SIDs {sorted(missing)[:10]}); missing or invalid GICS labels. "
            "Import evidenced company_attributes_history first."
        )


def _sector_lookup(
    sectors: dict, sector_snapshots: dict[str, dict] | None
) -> Callable[[str], dict]:
    """Look up the sector clock independently; dated gaps never use a fallback."""
    if sector_snapshots is None:
        return lambda day: sectors
    keys = sorted(sector_snapshots)

    def lookup(day: str) -> dict:
        position = bisect_right(keys, day) - 1
        return sector_snapshots[keys[position]] if position >= 0 else {}

    return lookup


def _load_sector_timeline(start: str, end: str, seed: dict[str, dict]) -> dict[str, dict]:
    """Load every attribute transition, including expiries and availability gaps."""
    if BusinessLabels.enabled():
        transitions = [(day,) for day in BusinessLabels().transition_dates(start, end)]
    else:
        with get_db(UNIVERSE_DB, read_only=True) as conn:
            transitions = conn.execute(
                "SELECT valid_from FROM company_attributes_history "
                "UNION SELECT valid_to FROM company_attributes_history "
                "UNION SELECT available_from FROM company_attributes_history"
            ).fetchall()
    dates = {start, *(day for (day,) in transitions if day is not None and start <= day <= end)}
    timeline = dict(seed)
    for day in sorted(dates - timeline.keys()):
        timeline[day] = _load_universe(as_of=day)
    return timeline


# ── Beta computation ───────────────────────────────────────────────────────────


def _compute_beta_60d(
    returns_wide: pd.DataFrame,
    pit_snap_dates: list[pd.Timestamp],
    pit_membership: dict[pd.Timestamp, set[str]],
) -> pd.DataFrame:
    """
    Rolling 60-day OLS beta for each stock vs the PIT R1000 market proxy.
    min_periods = 30. Result has same shape as returns_wide.

    Market proxy at trade date t = equal-weight mean of returns for stocks in
    R1000 as of t (latest PIT snapshot ≤ t). Without this, the proxy uses
    today's universe — survivorship + inclusion bias.
    """
    lookup = _pit_lookup(pit_snap_dates)
    cols = list(returns_wide.columns)
    snap_masks = {
        sd: np.fromiter((c in pit_membership[sd] for c in cols), dtype=bool, count=len(cols))
        for sd in pit_snap_dates
    }
    R = returns_wide.values
    mkt_arr = np.full(len(returns_wide), np.nan)
    for i, td in enumerate(returns_wide.index):
        mask = snap_masks[lookup(td)]
        row = R[i]
        valid = mask & np.isfinite(row)
        if valid.any():
            mkt_arr[i] = float(row[valid].mean())
    mkt = pd.Series(mkt_arr, index=returns_wide.index)

    betas = returns_wide.copy() * np.nan

    for col in returns_wide.columns:
        combined = pd.concat([returns_wide[col].rename("s"), mkt.rename("m")], axis=1).dropna()
        if len(combined) < 30:
            continue
        rc = combined["s"].rolling(60, min_periods=30).cov(combined["m"])
        rv = combined["m"].rolling(60, min_periods=30).var()
        b = (rc / rv).reindex(returns_wide.index)
        betas[col] = b

    return betas


# ── Exposure matrix ────────────────────────────────────────────────────────────


def _build_day_exposure(
    isins: list,
    isin_sector: dict,
    factor_snap: dict,  # {isin: {model_id: z_exposure, _MKTCAP_KEY: cap}}
    beta_map: dict,  # {isin: beta_60d_value}
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exposure matrix X (N×K), WLS weight vector (N,), and per-sector
    cap-weight vector (len(SECTORS),) for one trading day.

      • Market column (index 0): all 1s. Captures universe-wide return.
      • Sector dummies (indices SECTOR_START..SECTOR_END-1): binary 0/1.
      • Beta_60d (index BETA_IDX): rolling 60-day market beta.
      • Model factors (indices MODEL_START..end): cross-sectional model z-scores
        (direction-applied, orthogonalised per layout); missing → 0.
      • WLS weights = √mktcap from raw LMC (canonical Barra USE4 — large caps
        anchor the factor return estimates).
      • Cap-per-sector accumulates mktcap by GICS sector → used to build the
        cap-weighted sum-to-zero constraint Σ_s w_s f_sec_s = 0.
      • LMC is the issuer's cap on every listed share class (size and yields use it
        per SID); the issuer's √cap weight and its sector cap are split evenly across
        its SIDs in the day's regression, so each issuer counts once.
    """
    _require_sector_coverage("exposure matrix", set(isins), isin_sector)
    N = len(isins)
    X = np.zeros((N, K))
    weights = np.ones(N)
    cap_per_sector = np.zeros(len(SECTORS))

    # Market intercept (every stock loads 1.0)
    X[:, MARKET_IDX] = 1.0

    # SIDs per issuer among those with a cap today (an issuer's classes share its cap).
    siblings: dict = {}
    for isin in isins:
        fv = factor_snap.get(isin, {})
        lmc = fv.get(_MKTCAP_KEY)
        if lmc is not None and np.isfinite(lmc) and fv.get(_ISSUER_KEY) is not None:
            siblings[fv[_ISSUER_KEY]] = siblings.get(fv[_ISSUER_KEY], 0) + 1

    for i, isin in enumerate(isins):
        sector = isin_sector.get(isin)
        fvals = factor_snap.get(isin, {})

        # Sector dummy
        if sector in _SECTOR_IDX:
            s_idx = _SECTOR_IDX[sector]
            X[i, SECTOR_START + s_idx] = 1.0

        # Beta_60d
        b = beta_map.get(isin, np.nan)
        if b is not None and np.isfinite(float(b)):
            X[i, BETA_IDX] = float(b)

        # Model factors — cross-sectional z-scores
        for j, mid in enumerate(MODEL_IDS):
            z = fvals.get(mid)
            if z is not None and np.isfinite(z):
                X[i, MODEL_START + j] = z

        # WLS weight = √mktcap = exp(+lmc_raw/2). Cap is also used for the
        # sector sum-to-zero constraint (cap-weighted Barra convention).
        lmc_raw = fvals.get(_MKTCAP_KEY)
        if lmc_raw is not None and np.isfinite(lmc_raw):
            # An issuer's √cap weight and cap are split across its listed classes, so
            # the issuer's total regression weight is that of a single-class issuer.
            n_classes = siblings.get(fvals.get(_ISSUER_KEY), 1)
            cap = float(np.exp(lmc_raw)) / n_classes
            weights[i] = np.sqrt(cap * n_classes) / n_classes
            if sector in _SECTOR_IDX:
                cap_per_sector[_SECTOR_IDX[sector]] += cap

    weights = np.clip(weights, 1e-8, None)
    weights /= weights.mean()  # normalise so mean weight = 1
    return X, weights, cap_per_sector


# ── Constrained WLS cross-sectional regression ───────────────────────────────


def _wls_constrained(
    r: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    WLS regression r = X f + ε with weights w, subject to linear constraint c'f = 0.

    We carry a Market intercept column AND 11 sector dummies in X — without the
    constraint these are perfectly collinear (sum of sectors = market column).
    With the cap-weighted sum-to-zero constraint on sector factors, the market
    column absorbs the universe-wide return and the sector returns become pure
    deviations from market.

    Implementation: pick the index `ref` with the largest |c[ref]| as the
    "dependent" factor. Reparametrise so f[ref] = -Σ_{i≠ref} c[i]/c[ref] · f[i]
    and run the reduced (K-1)-column WLS via lstsq (SVD; handles any residual
    rank deficiency). Back-compute f[ref] from the constraint.

    If c is all zero (degenerate — no constrained factors that day), falls back
    to plain WLS via lstsq.
    """
    sw = np.sqrt(w)
    sw_r = r * sw
    sw_X = X * sw[:, None]

    if not np.any(c):
        f, _, _, _ = np.linalg.lstsq(sw_X, sw_r, rcond=None)
        return f, r - X @ f

    ref = int(np.argmax(np.abs(c)))
    keep = np.delete(np.arange(len(c)), ref)

    # Reduced design: substituting f[ref] = -Σ_{i in keep} (c[i]/c[ref]) f[i]
    # into Xf gives Σ_{i in keep} (X[:,i] - (c[i]/c[ref]) X[:,ref]) · f[i].
    ratio = c[keep] / c[ref]  # (K-1,)
    sw_X_red = sw_X[:, keep] - np.outer(sw_X[:, ref], ratio)  # (N, K-1)

    f_red, _, _, _ = np.linalg.lstsq(sw_X_red, sw_r, rcond=None)

    f = np.empty(len(c))
    f[keep] = f_red
    f[ref] = -float(ratio @ f_red)
    return f, r - X @ f


# ── Factor covariance: split-half-life EWMA + Newey-West ────────────────────


def _ewma_demean(F_hist: np.ndarray, hl: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute EWMA weights (normalised) and weighted-demeaned residuals U."""
    T = F_hist.shape[0]
    alpha = np.exp(-np.log(2.0) / hl)
    w = alpha ** np.arange(T - 1, -1, -1, dtype=float)
    w /= w.sum()
    mu = w @ F_hist
    U = np.sqrt(w[:, None]) * (F_hist - mu)
    return w, U


def _ewma_split_cov(F_hist: np.ndarray, hl_var: int, hl_corr: int, nw_lags: int) -> np.ndarray:
    """
    Two-half-life EWMA factor covariance.

      Variances (diag of F): EWMA at hl_var + Newey-West (Bartlett, nw_lags).
                             Short HL: variances react quickly to vol regime
                             changes; NW corrects daily-return autocorrelation.
      Correlations (off-d):  EWMA at hl_corr, no NW. Long HL: correlations are
                             more stable than variances — using a short HL on
                             correlations would make them whip around during
                             vol spikes.
      Reassembly: F = D^½ · R · D^½, then symmetrise.

    Spectral floor is applied separately by the caller after VRA scaling.
    """
    # ── Variance block (short HL + NW) ──────────────────────────────────────
    _, U_v = _ewma_demean(F_hist, hl_var)
    V_var = U_v.T @ U_v  # Γ₀
    for k in range(1, nw_lags + 1):
        Gk = U_v[:-k].T @ U_v[k:]
        bf = 1.0 - k / (nw_lags + 1)  # Bartlett kernel weight
        V_var += bf * (Gk + Gk.T)
    V_var = (V_var + V_var.T) / 2.0
    diag_var = np.maximum(np.diag(V_var), 1e-12)  # daily variances (NW-corrected)

    # ── Correlation block (long HL, no NW) ──────────────────────────────────
    _, U_c = _ewma_demean(F_hist, hl_corr)
    V_cov_c = U_c.T @ U_c
    V_cov_c = (V_cov_c + V_cov_c.T) / 2.0
    std_c = np.sqrt(np.maximum(np.diag(V_cov_c), 1e-12))
    R = V_cov_c / np.outer(std_c, std_c)
    np.clip(R, -1.0, 1.0, out=R)
    np.fill_diagonal(R, 1.0)

    # ── Reassemble ──────────────────────────────────────────────────────────
    D_sqrt = np.sqrt(diag_var)
    F = R * np.outer(D_sqrt, D_sqrt)
    return (F + F.T) / 2.0


def _spectral_floor(M: np.ndarray) -> np.ndarray:
    """Apply EIGENFLOOR to all eigenvalues of symmetric matrix M."""
    eigvals, eigvecs = np.linalg.eigh(M)
    return eigvecs @ np.diag(np.maximum(eigvals, EIGENFLOOR)) @ eigvecs.T


# ── Idiosyncratic variance: EWMA + Bayesian shrinkage ─────────────────────────


def _idio_variance(
    eps_sq_df: pd.DataFrame,  # (T, N) DataFrame of squared residuals, NaN where missing
    snap_ts: pd.Timestamp,
    hl: int,
    shrink: float,
) -> dict:
    """
    Per-stock EWMA of daily ε² up to snap_ts, annualised (×252), with
    Bayesian shrinkage (weight `shrink`) toward the cross-sectional mean.
    Returns {isin: annualised_idio_var}.
    """
    slice_df = eps_sq_df[eps_sq_df.index < snap_ts]
    if slice_df.empty:
        return {}

    T = len(slice_df)
    alpha = np.exp(-np.log(2.0) / hl)
    full_w = alpha ** np.arange(T - 1, -1, -1, dtype=float)  # (T,) unnormalised

    delta: dict = {}
    for col in slice_df.columns:
        col_data = slice_df[col].dropna()
        if len(col_data) < 5:
            continue
        # Weights at positions where this stock has data
        pos = slice_df.index.get_indexer(col_data.index)
        w_col = full_w[pos]
        w_col /= w_col.sum()
        delta[col] = float(w_col @ col_data.values) * 252.0

    if not delta:
        return delta

    mean_d = float(np.mean(list(delta.values())))
    for isin in delta:
        delta[isin] = (1.0 - shrink) * delta[isin] + shrink * mean_d

    return delta


# ── Volatility Regime Adjustment (split: factor B² + specific B²) ────────────


def _vra_split(
    f_df_pit: pd.DataFrame,  # (T_factor × K) factor returns (PIT, chronological)
    eps_sq_pit: pd.DataFrame,  # (T_eps × N_eps) squared residuals
    F_cov: np.ndarray,  # K×K annualised factor covariance (pre-VRA)
    delta: dict,  # {isin: annualised idio variance}
    window: int,
) -> tuple[float, float]:
    """
    Two bias-statistic VRA scalars, each clipped to [VRA_MIN, VRA_MAX]:

      B²_factor   = mean over factors k and last `window` days of
                    (f_t^k / σ̂_k_daily)²
                    where σ̂_k_daily = √(F_cov[k,k] / 252).
                    > 1 → factors more volatile than F predicts → scale F up.

      B²_specific = mean over stocks i and last `window` days of
                    (ε_t^i / σ̂_i_daily)²
                    where σ̂_i_daily = √(δ_i / 252).
                    > 1 → idio risk under-predicted → scale Δ up.

    Bias-statistic form is cleaner than the realised/predicted-variance ratio
    because each z-score is a standardised observation; the mean of z² is a
    well-behaved estimator of misspecification rather than a noisy ratio.
    """
    # ── Factor bias ─────────────────────────────────────────────────────────
    if f_df_pit.empty:
        B2_factor = 1.0
    else:
        f_recent = f_df_pit.iloc[-window:]
        sigma_factor_daily = np.sqrt(np.maximum(np.diag(F_cov) / 252.0, 1e-12))  # (K,)
        z_factor = f_recent.values / sigma_factor_daily[None, :]  # (T, K)
        B2_factor = float(np.nanmean(z_factor**2)) if np.isfinite(z_factor).any() else 1.0

    # ── Specific bias ───────────────────────────────────────────────────────
    if eps_sq_pit.empty or not delta:
        B2_specific = 1.0
    else:
        eps_sq_recent = eps_sq_pit.iloc[-window:]
        delta_daily = np.array([delta.get(c, np.nan) / 252.0 for c in eps_sq_recent.columns])
        with np.errstate(divide="ignore", invalid="ignore"):
            z2 = eps_sq_recent.values / delta_daily[None, :]
        B2_specific = float(np.nanmean(z2)) if np.isfinite(z2).any() else 1.0

    if not np.isfinite(B2_factor) or B2_factor <= 0:
        B2_factor = 1.0
    if not np.isfinite(B2_specific) or B2_specific <= 0:
        B2_specific = 1.0

    return (
        float(np.clip(B2_factor, VRA_MIN, VRA_MAX)),
        float(np.clip(B2_specific, VRA_MIN, VRA_MAX)),
    )


# ── Core computation ───────────────────────────────────────────────────────────


def _compute_all_factor_returns(
    returns_wide: pd.DataFrame,
    betas_wide: pd.DataFrame,
    isin_sector: dict,
    factor_snapshots: dict,
    pit_snap_dates: list[pd.Timestamp],
    pit_membership: dict[pd.Timestamp, set[str]],
    sector_snapshots: dict[str, dict] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run daily WLS cross-sectional regressions for all trading days.

    Returns:
        f_df:   (T_valid × K) DataFrame of factor returns indexed by trade date.
        eps_sq: (T_valid × N_all) DataFrame of squared residuals (NaN if stock
                not in regression on that day).
    """
    snap_keys = sorted(factor_snapshots.keys())
    trading_days = returns_wide.index

    f_data: dict = {}  # {date_str: ndarray(K)}
    eps_sq_data: dict = {}  # {date_str: {isin: eps²}}

    pit_lookup_fn = _pit_lookup(pit_snap_dates)
    sectors_at = _sector_lookup(isin_sector, sector_snapshots)

    log.info(
        "Running regressions (%d trading days × %d factors) — PIT R1000 universe ...",
        len(trading_days),
        K,
    )
    for idx, td in enumerate(trading_days):
        td_str = td.strftime("%Y-%m-%d")

        latest_snap = next((d for d in reversed(snap_keys) if d <= td_str), None)
        if latest_snap is None:
            continue

        fsnap = factor_snapshots[latest_snap]
        day_sectors = sectors_at(td_str)
        day_rets = returns_wide.loc[td].dropna()
        pit_isins = pit_membership[pit_lookup_fn(td)]
        _require_sector_coverage(
            td_str, set(day_rets.index) & fsnap.keys() & pit_isins, day_sectors
        )
        isins_day = [
            i for i in day_rets.index if i in day_sectors and i in fsnap and i in pit_isins
        ]

        if len(isins_day) < MIN_STOCKS:
            continue

        r_day = day_rets[isins_day].values
        beta_row = betas_wide.loc[td] if td in betas_wide.index else pd.Series(dtype=float)
        beta_map = beta_row.dropna().to_dict()

        X_day, w_day, cap_sec = _build_day_exposure(isins_day, day_sectors, fsnap, beta_map)

        # Build cap-weighted sum-to-zero constraint on sector factors only:
        # c is K-vector with cap weights at sector indices, 0 elsewhere.
        c = np.zeros(K)
        c[SECTOR_START:SECTOR_END] = cap_sec
        f_t, eps_t = _wls_constrained(r_day, X_day, w_day, c)

        f_data[td_str] = f_t
        eps_sq_data[td_str] = {isin: e**2 for isin, e in zip(isins_day, eps_t)}

        if (idx + 1) % 500 == 0:
            log.info("  ... %d/%d days", idx + 1, len(trading_days))

    # ── Build DataFrames ────────────────────────────────────────────────────
    if not f_data:
        raise RuntimeError("No valid regression days found. Check data sources.")

    f_df = pd.DataFrame.from_dict(f_data, orient="index", columns=FACTOR_NAMES)
    f_df.index = pd.to_datetime(f_df.index)
    f_df.sort_index(inplace=True)

    # Build eps_sq as wide DataFrame (trade_date × isin). from_dict handles the
    # dict-of-dicts directly (missing → NaN) — far faster than per-cell .loc.
    eps_sq_df = pd.DataFrame.from_dict(eps_sq_data, orient="index").astype(float)
    eps_sq_df.index = pd.to_datetime(eps_sq_df.index)
    eps_sq_df.sort_index(inplace=True)
    eps_sq_df.sort_index(axis=1, inplace=True)

    log.info("Done: %d days, %d stocks with residuals", len(f_df), eps_sq_df.shape[1])
    return f_df, eps_sq_df


def _build_and_save_snapshot(
    snap_date_str: str,
    returns_wide: pd.DataFrame,
    f_df: pd.DataFrame,
    eps_sq_df: pd.DataFrame,
    factor_snapshots: dict,
    isin_sector: dict,
    betas_wide: pd.DataFrame,
    conn: sqlite3.Connection,
    pit_snap_dates: list[pd.Timestamp],
    pit_membership: dict[pd.Timestamp, set[str]],
    sector_snapshots: dict[str, dict] | None = None,
) -> None:
    """Compute full Barra model for one snapshot date and write to risk.db."""
    snap_ts = pd.Timestamp(snap_date_str)
    snap_keys = sorted(factor_snapshots)
    latest_snap = next((day for day in reversed(snap_keys) if day <= snap_date_str), None)
    if latest_snap is None:
        raise ValueError(
            f"{snap_date_str}: no factor snapshot available on or before requested risk date"
        )
    fsnap_now = factor_snapshots[latest_snap]
    isin_sector = _sector_lookup(isin_sector, sector_snapshots)(snap_date_str)
    pit_now = pit_membership[_pit_lookup(pit_snap_dates)(snap_ts)]
    _require_sector_coverage(snap_date_str, set(fsnap_now) & pit_now, isin_sector)

    def _clear_snapshot() -> None:
        conn.execute("DELETE FROM factor_covariance WHERE snapshot_date=?", (snap_date_str,))
        conn.execute("DELETE FROM idiosyncratic_vars WHERE snapshot_date=?", (snap_date_str,))
        conn.execute("DELETE FROM factor_exposures WHERE snapshot_date=?", (snap_date_str,))

    # Strict point-in-time: all time-series data must precede snap_ts so that
    # the same-day returns are never used in the covariance estimate (look-ahead
    # bias). Historical --backfill runs respect this too, so all snapshots are
    # built consistently from T-1 data.
    f_df_pit = f_df[f_df.index < snap_ts]
    returns_pit = returns_wide[returns_wide.index < snap_ts]
    eps_sq_pit = eps_sq_df[eps_sq_df.index < snap_ts]
    betas_pit = betas_wide[betas_wide.index < snap_ts]

    if len(f_df_pit) < 60:
        _clear_snapshot()
        conn.commit()
        log.warning("Insufficient history for %s — skipping.", snap_date_str)
        return

    F_hist = f_df_pit.values  # (T, K)

    # ── Factor covariance: two-half-life EWMA ────────────────────────────────
    # Variances (diag) at HL_FACTOR_VAR + NW; correlations at HL_FACTOR_CORR.
    # Returned in daily units; annualise so portfolio variance via
    # ||L_barra.T @ w||² matches risk.db's annual convention.
    F_cov = _ewma_split_cov(F_hist, HL_FACTOR_VAR, HL_FACTOR_CORR, NW_LAGS) * 252.0

    # ── Idiosyncratic variance ───────────────────────────────────────────────
    delta = _idio_variance(eps_sq_pit, snap_ts, HL_IDIO, SHRINK_IDIO)

    # Use the last available trading day strictly before snap_date for betas
    beta_row = betas_pit.iloc[-1] if not betas_pit.empty else betas_wide.iloc[-1]
    beta_map_now = beta_row.dropna().to_dict()

    # ── Split VRA: factor-bias and specific-bias ─────────────────────────────
    # PIT-filter the snapshot universe: include only stocks in R1000 at snap_date.
    isins_snap = [i for i in fsnap_now if i in isin_sector and i in pit_now]
    B2_factor, B2_specific = _vra_split(f_df_pit, eps_sq_pit, F_cov, delta, VRA_WINDOW)
    if abs(B2_factor - 1.0) > 0.01 or abs(B2_specific - 1.0) > 0.01:
        log.info("VRA: B²_factor=%.3f  B²_specific=%.3f", B2_factor, B2_specific)
    F_cov = B2_factor * F_cov
    delta = {isin: B2_specific * v for isin, v in delta.items()}
    if delta:
        finite_delta = [float(v) for v in delta.values() if np.isfinite(v)]
        delta_default = float(np.median(finite_delta)) if finite_delta else 0.04
        missing_delta = [isin for isin in isins_snap if isin not in delta]
        if missing_delta:
            for isin in missing_delta:
                delta[isin] = delta_default
            log.warning(
                "Assigned median idiosyncratic variance %.6f to %d exposed names "
                "without residual history.",
                delta_default,
                len(missing_delta),
            )

    # ── Spectral floor ───────────────────────────────────────────────────────
    F_cov = _spectral_floor(F_cov)

    # ── Exposure matrix at snapshot date ────────────────────────────────────
    X_now, _, _ = _build_day_exposure(isins_snap, isin_sector, fsnap_now, beta_map_now)

    # ── Persist ──────────────────────────────────────────────────────────────
    cov_blob = zlib.compress(F_cov.astype(np.float32).tobytes())
    conn.execute(
        "INSERT OR REPLACE INTO factor_covariance "
        "(snapshot_date, factor_names, cov_blob) VALUES (?,?,?)",
        (snap_date_str, json.dumps(FACTOR_NAMES), cov_blob),
    )

    conn.execute("DELETE FROM idiosyncratic_vars WHERE snapshot_date=?", (snap_date_str,))
    if delta:
        write_research_rows(
            conn,
            "idiosyncratic_vars",
            ["snapshot_date", "sid", "idio_var"],
            [(snap_date_str, isin, float(v)) for isin, v in delta.items()],
        )

    conn.execute("DELETE FROM factor_exposures WHERE snapshot_date=?", (snap_date_str,))
    exp_rows = [
        (snap_date_str, isin, fn, float(X_now[i, j]))
        for i, isin in enumerate(isins_snap)
        for j, fn in enumerate(FACTOR_NAMES)
        if X_now[i, j] != 0.0
    ]
    if exp_rows:
        write_research_rows(
            conn,
            "factor_exposures",
            ["snapshot_date", "sid", "factor_id", "exposure"],
            exp_rows,
        )
    references.record_provenance(
        conn, "barra", references.ReferenceStore().resolve_weight_sets([snap_date_str])
    )
    conn.commit()

    log.info(
        "Saved snapshot %s: F(%dx%d), δ(%d stocks), X(%dx%d), VRA_factor=%.3f  VRA_specific=%.3f",
        snap_date_str,
        K,
        K,
        len(delta),
        len(isins_snap),
        K,
        B2_factor,
        B2_specific,
    )


# ── Snapshot date helpers ──────────────────────────────────────────────────────


def _most_recent_friday() -> str:
    d = date.today()
    while d.weekday() != 4:  # 4 = Friday
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


# ── Main entry point ───────────────────────────────────────────────────────────


def _compute_and_save_factor_momentum(snapshot_dates: list[str]) -> None:
    """Write the stock-level factor-momentum analysis signal to models.db.

    For each security on each snapshot date:
        signal = Σ_f  exposure_{security,f} × rbar_f
    over the style factors ``FM_STYLE`` (Barra model factors excluding stock
    momentum). ``rbar_f`` is factor f's Barra regressed pure-factor return,
    trailing ``FM_W6``/``FM_W12`` days, compounded and vol-normalised
    (cumret / (daily-vol·√n)), blended 50/50.

    Reads the risk model this run just persisted, so the signal always refreshes
    in lockstep with every Barra rebuild/restatement. Writes ``model_value`` (raw
    signal) and ``model_value_z`` (cross-sectional winsorized z — the same
    normalisation ``create_models.compute_model_zscores`` applies, so the value is
    correct immediately and idempotent if re-z-scored later). ANALYSIS-ONLY: not a
    Barra risk factor and not an ALP001 leg, so it never affects portfolio
    construction.
    """
    if not snapshot_dates:
        return
    log.info(
        "Computing factor-momentum analysis signal (%s) for %d snapshot(s)...",
        FM_MODEL_ID,
        len(snapshot_dates),
    )
    ph = ",".join("?" * len(FM_STYLE))
    with get_db(RISK_DB) as rconn:
        fr = pd.read_sql_query(
            f"SELECT trade_date, factor_id, factor_return FROM factor_returns "
            f"WHERE factor_id IN ({ph})",
            rconn,
            params=FM_STYLE,
        )
        if fr.empty:
            log.warning("No factor returns in risk.db — skipping factor momentum.")
            return
        fr["trade_date"] = pd.to_datetime(fr["trade_date"])
        F = fr.pivot(index="trade_date", columns="factor_id", values="factor_return").sort_index()

        def _rbar(snap_ts: pd.Timestamp, win: int) -> pd.Series:
            # STRICTLY before the snapshot: the snapshot day's factor return is
            # built from that day's stock returns, which the backtest's holding
            # window ([snap, next_snap)) also earns — using "< snap" removes that
            # 1-day overlap and aligns the signal cutoff with the holding start.
            sl = F[F.index < snap_ts].tail(win)
            if len(sl) < 20:
                return pd.Series(np.nan, index=F.columns)
            return ((1.0 + sl).prod() - 1.0) / (sl.std(ddof=1) * np.sqrt(len(sl)) + 1e-12)

        out_rows: list[tuple] = []
        for snap in snapshot_dates:
            snap_ts = pd.Timestamp(snap)
            rb = 0.5 * _rbar(snap_ts, FM_W6).reindex(FM_STYLE) + 0.5 * _rbar(
                snap_ts, FM_W12
            ).reindex(FM_STYLE)
            if rb.isna().all():
                log.warning("  %s: insufficient factor-return history — skipped.", snap)
                continue
            exp = pd.read_sql_query(
                f"SELECT sid AS security_id, factor_id, exposure FROM factor_exposures "
                f"WHERE snapshot_date = ? AND factor_id IN ({ph})",
                rconn,
                params=[snap, *FM_STYLE],
            )
            if exp.empty:
                log.warning("  %s: no Barra exposures — skipped.", snap)
                continue
            X = exp.pivot(index="security_id", columns="factor_id", values="exposure").reindex(
                columns=FM_STYLE
            )
            signal = (X * rb).sum(axis=1, min_count=1).dropna()
            if len(signal) < MIN_STOCKS:
                log.warning("  %s: only %d names with a signal — skipped.", snap, len(signal))
                continue
            zed = winsorized_zscore(signal)
            for sid, raw in signal.items():
                zv = zed.get(sid)
                out_rows.append(
                    (
                        snap,
                        FM_MODEL_ID,
                        sid,
                        float(raw),
                        float(zv) if zv is not None and np.isfinite(zv) else None,
                        0,
                    )
                )

    if not out_rows:
        log.warning("Factor momentum produced no rows — nothing written.")
        return
    dates_written = sorted({r[0] for r in out_rows})
    with get_db(MODELS_DB) as mconn:
        ensure_analytical_schema(mconn, "models")
        # Clear this model's rows for the rebuilt dates (drops names that left the
        # universe), then insert fresh — one atomic transaction.
        mconn.executemany(
            "DELETE FROM models WHERE model_id = ? AND data_date = ?",
            [(FM_MODEL_ID, d) for d in dates_written],
        )
        write_research_rows(
            mconn,
            "models",
            [
                "data_date",
                "model_id",
                "sid",
                "model_value",
                "model_value_z",
                "is_composite",
            ],
            out_rows,
        )
        mconn.commit()
    log.info(
        "  %s factor-momentum rows written across %d snapshot(s).",
        f"{len(out_rows):,}",
        len(dates_written),
    )


def _rebuild_alpha_with_fm(snapshot_dates: list[str]) -> None:
    """Finalise the ALP001 alpha composite INCLUDING the factor-momentum leg.

    ALP001 cannot be finalised in create_models because its FMOM001 leg is produced
    by ``_compute_and_save_factor_momentum`` above, which needs the Barra factor
    returns this run just persisted. create_models builds a provisional, FM-less
    ALP001 (it strips EXTERNAL-sourced legs); this overwrites it with the
    authoritative FM-inclusive composite for ``snapshot_dates``.

    Recipe is identical to ``create_models.compute_alpha_models`` — blend base
    ``model_value``, treat missing legs as neutral then shrink by coverage, then
    winsorised z — with one special case: the FM leg has no base-scale model_value
    (raw exposure·return dot-product), so it enters scaled to ``FM_SCALE_REF``'s
    per-date model_value std (see the module constant note).
    """
    if not snapshot_dates:
        return
    store = references.ReferenceStore()
    weight_sets = store.resolve_weight_sets(snapshot_dates)
    weights_by_set = {}
    for weight_set in set(weight_sets.values()):
        legs = store.weights_for(snapshot_dates[0], weight_set_id=weight_set)
        legs = legs[legs["ModelID"] == ALPHA_COMPOSITE_ID]
        weights_by_set[weight_set] = dict(zip(legs["Factors"], legs["Weights"].astype(float)))
    fm_used = any(FM_MODEL_ID in w for w in weights_by_set.values())
    # FM_SCALE_REF is read even when it is not a leg: it only scales the FM leg.
    base_legs = sorted(
        {m for w in weights_by_set.values() for m in w if m != FM_MODEL_ID} | {FM_SCALE_REF}
    )
    log.info(
        "Finalising %s composite (incl %s leg) for %d snapshot(s)...",
        ALPHA_COMPOSITE_ID,
        FM_MODEL_ID,
        len(snapshot_dates),
    )

    ph_dates = ",".join("?" * len(snapshot_dates))
    with get_db(MODELS_DB) as conn:
        ensure_analytical_schema(conn, "models")
        built = references.read_provenance(conn, "models")
        mixed = [d for d in snapshot_dates if d in built and built[d][1] != weight_sets[d]]
        if mixed:
            raise ValueError(
                f"base models for {mixed[:5]} were built with other weight sets; "
                "rerun create_models for these dates first"
            )
        ph_base = ",".join("?" * len(base_legs))
        base = pd.read_sql_query(
            f"SELECT data_date, model_id, sid AS security_id, model_value FROM models "
            f"WHERE is_composite = 0 AND model_id IN ({ph_base}) "
            f"AND data_date IN ({ph_dates})",
            conn,
            params=[*base_legs, *snapshot_dates],
        )
        if base.empty:
            log.warning("No base-model rows for the requested dates — alpha rebuild skipped.")
            return
        base = base[np.isfinite(base["model_value"])]

        allrows = base[["data_date", "model_id", "security_id", "model_value"]]
        if fm_used:
            fm = pd.read_sql_query(
                f"SELECT data_date, sid AS security_id, model_value_z FROM models "
                f"WHERE model_id = ? AND data_date IN ({ph_dates}) "
                f"AND model_value_z IS NOT NULL",
                conn,
                params=[FM_MODEL_ID, *snapshot_dates],
            )
            # FM scaled to the reference leg's per-date model_value dispersion.
            ref_std = (
                base[base["model_id"] == FM_SCALE_REF]
                .groupby("data_date")["model_value"]
                .std(ddof=1)
            )
            if fm.empty or ref_std.empty:
                log.warning(
                    "No %s (or %s) rows for the dates — %s built WITHOUT the FM leg.",
                    FM_MODEL_ID,
                    FM_SCALE_REF,
                    ALPHA_COMPOSITE_ID,
                )
            else:
                fm = fm.assign(
                    model_id=FM_MODEL_ID,
                    model_value=fm["model_value_z"] * fm["data_date"].map(ref_std),
                )[["data_date", "model_id", "security_id", "model_value"]]
                fm = fm[np.isfinite(fm["model_value"])]
                allrows = pd.concat([allrows, fm], ignore_index=True)

        out_rows: list[tuple] = []
        for d, g in allrows.groupby("data_date"):
            weights = weights_by_set[weight_sets[d]]
            w, total_w = pd.Series(weights), sum(weights.values())
            wide = g.pivot_table(
                index="security_id", columns="model_id", values="model_value", aggfunc="first"
            )
            for m in weights:
                if m not in wide.columns:
                    wide[m] = np.nan
            wide = wide[list(weights)]
            valid_w = wide.notna().mul(w, axis=1).sum(axis=1)  # Σ weights of present legs
            score = wide.mul(w, axis=1).sum(axis=1, min_count=1)  # Σ value·weight over present
            mv = ((score / total_w) * (valid_w / total_w))[valid_w > 0]
            if mv.empty:
                continue
            zed = winsorized_zscore(mv)
            for sid, raw in mv.items():
                zv = zed.get(sid)
                out_rows.append(
                    (
                        d,
                        ALPHA_COMPOSITE_ID,
                        sid,
                        float(raw),
                        float(zv) if zv is not None and np.isfinite(zv) else None,
                        1,
                    )
                )

        if not out_rows:
            log.warning("Alpha rebuild produced no rows — %s left unchanged.", ALPHA_COMPOSITE_ID)
            return
        dates_written = sorted({r[0] for r in out_rows})
        conn.executemany(
            "DELETE FROM models WHERE model_id = ? AND data_date = ?",
            [(ALPHA_COMPOSITE_ID, d) for d in dates_written],
        )
        write_research_rows(
            conn,
            "models",
            [
                "data_date",
                "model_id",
                "sid",
                "model_value",
                "model_value_z",
                "is_composite",
            ],
            out_rows,
        )
        references.record_provenance(conn, "alpha", {d: weight_sets[d] for d in dates_written})
        conn.commit()
    log.info(
        "  %s %s rows written across %d snapshot(s).",
        f"{len(out_rows):,}",
        ALPHA_COMPOSITE_ID,
        len(dates_written),
    )


def _require_single_layout(snapshot_dates: list[str]) -> None:
    """Refuse a run that would leave risk.db with snapshots in two factor layouts.

    Changing the layout (e.g. switching CLASSIFICATION_SOURCE) needs a run that
    rebuilds every stored snapshot, i.e. --backfill over all stored dates.
    """
    if not Path(RISK_DB).is_file():
        return
    with get_db(RISK_DB, read_only=True) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='factor_covariance'"
        ).fetchone():
            return
        stored = conn.execute(
            "SELECT snapshot_date, factor_names FROM factor_covariance"
        ).fetchall()
        built = references.read_provenance(conn, "barra")
    layout = references.barra_layout_key()
    keys = {r: references.barra_layout_key(r) for r in {r for r, _ in built.values()}}
    stale = sorted(
        d
        for d, names in stored
        if json.loads(names) != FACTOR_NAMES or (d in built and keys[built[d][0]] != layout)
    )
    left = [d for d in stale if d not in set(snapshot_dates)]
    if left:
        raise ValueError(
            f"risk.db has {len(stale)} snapshots in a different factor layout "
            f"(e.g. {left[:3]}); this run would mix layouts. Rebuild all of them with "
            "--backfill (and remove dates outside the schedule) or revert the layout change."
        )


def main(snapshot_dates: list[str]) -> None:
    log.info("=== Barra Factor Risk Model ===")
    _require_single_layout(snapshot_dates)

    # Production reads always use the dated sector timeline below.
    isin_sector: dict = {}

    membership_label = "+".join(PIT_MEMBERSHIP_INDEXES)
    log.info("Loading PIT %s membership ...", membership_label)
    pit_snap_dates, pit_membership = _load_pit_membership()
    log.info(
        "  %d snapshots: %s → %s, %d unique ISINs ever in %s",
        len(pit_snap_dates),
        pit_snap_dates[0].date(),
        pit_snap_dates[-1].date(),
        len({i for s in pit_membership.values() for i in s}),
        membership_label,
    )

    log.info("Loading factor snapshots...")
    factor_snapshots = _load_factor_snapshots()
    sector_snapshots = {date: _load_universe(as_of=date) for date in factor_snapshots}
    pit_lookup = _pit_lookup(pit_snap_dates)
    for day, exposures in factor_snapshots.items():
        required = set(exposures) & pit_membership[pit_lookup(pd.Timestamp(day))]
        _require_sector_coverage(day, required, sector_snapshots[day])
    log.info(
        "  %d snapshots, %d stock-snapshot rows",
        len(factor_snapshots),
        sum(len(v) for v in factor_snapshots.values()),
    )

    log.info("Loading returns...")
    returns_wide = _load_returns_wide()
    log.info("  %d trading days, %d stocks", len(returns_wide), returns_wide.shape[1])
    log.info("  Period: %s → %s", returns_wide.index[0].date(), returns_wide.index[-1].date())

    if returns_wide.index[0] < pit_snap_dates[0]:
        n_pre = int((returns_wide.index < pit_snap_dates[0]).sum())
        log.warning(
            "Returns extend %d trading days before earliest PIT R1000 snapshot (%s); "
            "those dates use the earliest snapshot as fallback (mild look-ahead, bounded).",
            n_pre,
            pit_snap_dates[0].date(),
        )

    dates = [*factor_snapshots, *snapshot_dates]
    sector_snapshots = _load_sector_timeline(
        min(dates), max([*dates, returns_wide.index[-1].strftime("%Y-%m-%d")]), sector_snapshots
    )
    sectors_at = _sector_lookup({}, sector_snapshots)
    factor_dates = sorted(factor_snapshots)
    for day in snapshot_dates:
        factor_day = next((d for d in reversed(factor_dates) if d <= day), None)
        if factor_day is None:
            raise ValueError(
                f"{day}: no factor snapshot available on or before requested risk date"
            )
        required = set(factor_snapshots[factor_day]) & pit_membership[pit_lookup(pd.Timestamp(day))]
        _require_sector_coverage(day, required, sectors_at(day))

    log.info("Computing rolling 60-day betas (PIT R1000 market proxy)...")
    betas_wide = _compute_beta_60d(returns_wide, pit_snap_dates, pit_membership)

    log.info("Computing daily factor returns (PIT R1000 universe)...")
    f_df, eps_sq_df = _compute_all_factor_returns(
        returns_wide,
        betas_wide,
        isin_sector,
        factor_snapshots,
        pit_snap_dates,
        pit_membership,
        sector_snapshots,
    )

    conn = _init_db()

    # Persist all factor returns (INSERT OR REPLACE for idempotency)
    log.info("Saving factor returns to DB...")
    # Self-heal: drop any factor_returns left by a previous factor layout so the
    # table never mixes old style/fundamental ids with the current model factors.
    _ph = ",".join("?" * len(FACTOR_NAMES))
    conn.execute(f"DELETE FROM factor_returns WHERE factor_id NOT IN ({_ph})", FACTOR_NAMES)
    rows = [
        (ts.strftime("%Y-%m-%d"), fn, float(val))
        for ts, row in f_df.iterrows()
        for fn, val in zip(FACTOR_NAMES, row.values)
        if np.isfinite(val)
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO factor_returns (trade_date, factor_id, factor_return) VALUES (?,?,?)",
        rows,
    )
    conn.commit()
    log.info("  %s factor return rows saved", f"{len(rows):,}")

    # Build snapshots where we have at least some factor returns before the snap
    # date (strict PIT: snap-date returns are never used). Allow up to 7 calendar
    # days gap so a Friday snapshot builds when only Thursday returns are in DB.
    last_fr = f_df.index[-1].date()
    snap_dates_filtered = [
        d for d in snapshot_dates if date.fromisoformat(d) <= last_fr + timedelta(days=7)
    ]
    log.info("Building %d Barra snapshot(s)...", len(snap_dates_filtered))
    for snap_date_str in snap_dates_filtered:
        _build_and_save_snapshot(
            snap_date_str,
            returns_wide,
            f_df,
            eps_sq_df,
            factor_snapshots,
            isin_sector,
            betas_wide,
            conn,
            pit_snap_dates,
            pit_membership,
            sector_snapshots,
        )

    conn.close()

    # Factor-momentum signal — computed after the risk model is persisted (reads it
    # back), so it always refreshes with every Barra build/restatement. Then finalise
    # the ALP001 alpha composite with the FM leg (create_models built it FM-less).
    _compute_and_save_factor_momentum(snap_dates_filtered)
    _rebuild_alpha_with_fm(snap_dates_filtered)

    log.info("Done.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Barra-equivalent factor risk model.")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--backfill",
        action="store_true",
        help="Compute snapshots for all dates in factors.db snapshot_dates table.",
    )
    grp.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        action="append",
        dest="dates",
        help="Compute a snapshot for the given date (repeatable: --date D1 --date D2).",
    )
    grp.add_argument(
        "--factor-momentum-only",
        action="store_true",
        dest="fm_only",
        help="(Re)compute ONLY the factor-momentum analysis signal (FMOM001) from the "
        "existing risk.db for all Barra snapshots, without rebuilding the risk model.",
    )
    args = parser.parse_args()
    references.pin_run()

    if args.fm_only:
        with get_db(RISK_DB) as rconn:
            fm_dates = [
                r[0]
                for r in rconn.execute(
                    "SELECT DISTINCT snapshot_date FROM factor_exposures ORDER BY snapshot_date"
                ).fetchall()
            ]
        if not fm_dates:
            log.error("No Barra snapshots in risk.db — run --backfill first.")
            sys.exit(1)
        _compute_and_save_factor_momentum(fm_dates)
        _rebuild_alpha_with_fm(fm_dates)
        sys.exit(0)

    if args.backfill:
        dates = _get_snapshot_dates()
        log.info("Backfill: %d snapshots from %s to %s", len(dates), dates[0], dates[-1])
    elif args.dates:
        dates = sorted(set(args.dates))
    else:
        dates = [_most_recent_friday()]
        log.info("Snapshot for most-recent Friday: %s", dates[0])

    main(dates)
