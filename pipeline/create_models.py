"""
create_models.py — Build factor models by combining pre-computed z-scores from factors.db.

Models: Profitability, Defensive Quality, Value, Growth, Momentum, Size (base models) and Alpha (composite).

Factor z-scores are read from factors.db (already winsorized cross-sectionally per
data_date/factor).  Model scores are also winsorized and z-scored within each
(data_date, model_id) cross-section so all model scores are on a comparable scale.

Usage:
  python create_models.py              # process all dates in factors.db
  python create_models.py --date DATE  # single date only

Run after create_factors.py.
"""

import argparse
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import references

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    FACTORS_DB,
    MODELS_DB,
    UNIVERSE_DB,
)
from pipeline.security_storage import (
    atomic_write,
    ensure_analytical_schema,
    master_sids,
    write_research_rows,
)
from utils import (
    factor_applies_to_company,
    get_db,
    get_logger,
    winsorized_zscore,
)

log = get_logger("create_models")

# Missing-but-applicable factors are treated as neutral rather than removed from
# the denominator, then the score is shrunk by the valid/applicable coverage ratio.
# This prevents sparse names from receiving full-conviction model scores from a
# small set of extreme available factors, while sector overrides still exclude
# factors that genuinely do not apply to a company type.


# ---------------------------------------------------------------------------
# Reference loading
# ---------------------------------------------------------------------------


def load_factor_directions() -> dict:
    """Returns {factor_id: direction (1 or -1)} from the factors reference."""
    df = references.read("factors")
    return dict(zip(df["factor_id"], df["direction"].astype(int)))


def load_models_reference(as_of: str | None = None) -> dict:
    """
    Returns {model_name: {model_id, is_composite,
                          weights:  {factor_id: weight},
                          sectors:  {factor_id: frozenset|None}}}.

    `sectors[factor_id]` is the optional `sector_type` override from
    the models reference: a pipe-separated set of company sector_types the factor
    applies to within this model (e.g. earnings yield = general|financial, FFO
    yield = reit). None means no override — fall back to the factor's own
    sector gating from the factors reference.
    """
    models: dict = {}
    external_ids: set = set()
    for row in references.read("models", as_of=as_of).fillna("").to_dict("records"):
        name = row["Model"]
        model_id = row["ModelID"]
        factor_id = row["Factors"]
        # Externally-computed models (e.g. FMOM001, built in create_barra from
        # risk.db) carry the EXTERNAL sentinel — never build them here.
        if factor_id == "EXTERNAL":
            external_ids.add(model_id)
            continue
        weight = float(row["Weights"])
        is_composite = bool(int(row["IsComposite"]))
        override_raw = str(row["sector_type"]).strip()
        override = frozenset(s.strip() for s in override_raw.split("|")) if override_raw else None
        if name not in models:
            models[name] = {
                "model_id": model_id,
                "is_composite": is_composite,
                "weights": {},
                "sectors": {},
                "neutralise_against": tuple(
                    t for t in str(row.get("neutralise_against", "")).split("|") if t.strip()
                ),
            }
        models[name]["weights"][factor_id] = weight
        models[name]["sectors"][factor_id] = override
    # Strip EXTERNAL-sourced legs (e.g. FMOM001) from any composite: they are
    # finalised in create_barra AFTER the Barra factor returns they depend on exist.
    # create_models builds only a provisional FM-less composite, which create_barra
    # ._rebuild_alpha_with_fm then overwrites with the authoritative version.
    for info in models.values():
        for ext in external_ids:
            info["weights"].pop(ext, None)
            info["sectors"].pop(ext, None)
    return models


def load_factor_sector_types() -> dict:
    """{factor_id: factor-layer sector_type} from the factors reference (default 'all')."""
    df = references.read("factors")
    return dict(zip(df["factor_id"], df["sector_type"].fillna("all")))


def load_security_sector_types(as_of: str) -> dict:
    """Date-correct classification keyed by integer SID."""
    from securities.data import metadata_by_sid

    with get_db(UNIVERSE_DB) as conn:
        frame = metadata_by_sid(conn, as_of=as_of)
    return frame.set_index("sid")["sector_type"].to_dict()


def get_base_models(models: dict) -> dict:
    model_ids = {info["model_id"] for info in models.values()}
    return {n: m for n, m in models.items() if not any(f in model_ids for f in m["weights"])}


def get_alpha_models(models: dict) -> dict:
    model_ids = {info["model_id"] for info in models.values()}
    return {n: m for n, m in models.items() if any(f in model_ids for f in m["weights"])}


# ---------------------------------------------------------------------------
# Factor data loading
# ---------------------------------------------------------------------------


def load_factors_zscores(date_filter: list[str] | str | None = None) -> dict:
    """
    Returns {data_date: {sid: {factor_id: z_score}}}.

    date_filter — if provided, only load rows for that specific date or list of dates.
    """
    with get_db(FACTORS_DB) as conn:
        if date_filter:
            dates = [date_filter] if isinstance(date_filter, str) else list(date_filter)
            placeholders = ",".join("?" * len(dates))
            rows = conn.execute(
                f"SELECT data_date, sid, factor_id, factor_value_z "
                f"FROM factors WHERE factor_value_z IS NOT NULL AND data_date IN ({placeholders})",
                dates,
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT data_date, sid, factor_id, factor_value_z "
                "FROM factors WHERE factor_value_z IS NOT NULL"
            ).fetchall()

    from securities.data import validate_research_rows

    frame = validate_research_rows(
        pd.DataFrame(rows, columns=["data_date", "sid", "factor_id", "factor_value_z"]),
        ["data_date", "factor_id", "sid"],
        master_sids(),
        context="model factor inputs",
    )
    data: dict = {}
    for data_date, security_id, factor_id, z in frame.itertuples(index=False, name=None):
        data.setdefault(data_date, {}).setdefault(security_id, {})[factor_id] = z
    return data


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------


def setup_models_db(conn: sqlite3.Connection, clean: bool = False) -> None:
    with atomic_write(conn):
        if clean:
            log.info("Dropping models table (--clean flag) — will rebuild from scratch")
            conn.execute("DROP TABLE IF EXISTS models")
        ensure_analytical_schema(conn, "models")
    conn.commit()
    conn.execute("PRAGMA journal_mode=WAL")


# ---------------------------------------------------------------------------
# Model computation
# ---------------------------------------------------------------------------


def _validate_sector_types(data_date: str, securities: dict, sector_types: dict) -> None:
    """Require classifications before replacing any model snapshot."""
    missing = [key for key in securities if sector_types.get(key) is None]
    if missing:
        raise ValueError(f"{data_date}: missing dated company classification: {missing[:10]}")


def compute_base_models(
    conn: sqlite3.Connection,
    base_models: dict,
    factors_data: dict,
    factor_directions: dict,
    factor_sector_types: dict,
    security_sector_types: dict,
) -> int:
    """Score each base model as a weighted sum of direction-adjusted factor z-scores.

    For each security only the factors that apply to its sector contribute to the
    denominator (`applicable_weight`). Missing but applicable factors contribute
    neutral zero, and the resulting score is multiplied by valid/applicable
    coverage as a confidence shrink. Factors that are structurally inapplicable
    to a sector are excluded entirely.
    """
    rows = []
    for data_date, securities in factors_data.items():
        # Classifications change independently of identifiers; resolve per date.
        sector_types = security_sector_types[data_date]
        _validate_sector_types(data_date, securities, sector_types)
        for model_name, model_info in base_models.items():
            model_id = model_info["model_id"]
            is_composite = int(model_info["is_composite"])
            weights = model_info["weights"]
            overrides = model_info["sectors"]
            for security_id, factor_zscores in securities.items():
                ctype = sector_types[security_id]
                score = 0.0
                valid_weight = 0.0
                applicable_weight = 0.0
                for factor_id, weight in weights.items():
                    override = overrides.get(factor_id)
                    if override is not None:
                        applies = ctype in override
                    else:
                        applies = factor_applies_to_company(
                            factor_sector_types.get(factor_id, "all"), ctype
                        )
                    if not applies:
                        continue
                    applicable_weight += weight
                    z = factor_zscores.get(factor_id)
                    if z is not None and not math.isnan(z):
                        direction = factor_directions.get(factor_id, 1)
                        score += z * weight * direction
                        valid_weight += weight
                if applicable_weight > 0 and valid_weight > 0:
                    coverage = valid_weight / applicable_weight
                    rows.append(
                        (
                            data_date,
                            model_id,
                            security_id,
                            (score / applicable_weight) * coverage,
                            is_composite,
                        )
                    )

    write_research_rows(
        conn,
        "models",
        ["data_date", "model_id", "sid", "model_value", "is_composite"],
        rows,
    )
    # No commit here — caller commits after alpha models and z-scores are also written,
    # so base + alpha + z-score updates land in one atomic transaction.
    return len(rows)


# Neutralisation needs enough names for a stable cross-sectional fit.
MIN_NEUTRALISE_NAMES = 30


def neutralise_scores(source: pd.Series, targets: pd.DataFrame) -> pd.Series | None:
    """Residual of ``source`` on ``targets`` (equal-weighted OLS with intercept), rescaled to
    the source's own cross-sectional mean and std so blend weights keep their meaning.

    The fit uses names with every value present. A name missing a target takes that target's
    fit-sample mean (only the intercept applies); names missing the source stay missing.
    Returns None when the fit is unusable (too few names, rank-deficient, or nothing left of
    the source on the fit sample).
    """
    source = source.dropna()
    targets = targets.reindex(source.index)
    complete = targets.notna().all(axis=1)
    if complete.sum() < MIN_NEUTRALISE_NAMES:
        return None
    fit_x = targets[complete].to_numpy(float)
    design = np.column_stack([np.ones(len(fit_x)), fit_x])
    fit_y = source[complete].to_numpy(float)
    beta, _, rank, _ = np.linalg.lstsq(design, fit_y, rcond=None)
    if rank < design.shape[1] or (fit_y - design @ beta).std() < 1e-9:
        return None
    filled = targets.fillna(targets[complete].mean()).to_numpy(float)
    residual = source.to_numpy(float) - np.column_stack([np.ones(len(filled)), filled]) @ beta
    scaled = (residual - residual.mean()) / residual.std() * source.std(ddof=0) + source.mean()
    return pd.Series(scaled, index=source.index)


def neutralise_base_models(conn: sqlite3.Connection, base_models: dict, dates: list[str]) -> None:
    """Replace each tagged base model's scores with its residual on its target models.

    Runs after base models and before the alpha blend, inside the caller's transaction, so
    alpha, z-scores and Barra all see the neutral score (e.g. Short Interest net of Size and
    Liquidity). Targets are raw base-model scores, which the validator keeps un-neutralised.
    """
    tagged = {m["model_id"]: m["neutralise_against"] for m in base_models.values()}
    tagged = {mid: targets for mid, targets in tagged.items() if targets}
    if not tagged:
        return
    ids = sorted(set(tagged) | {t for targets in tagged.values() for t in targets})
    marks = ",".join("?" * len(ids))
    for day in dates:
        wide = pd.read_sql_query(
            f"SELECT sid, model_id, model_value FROM models WHERE data_date = ? "
            f"AND model_id IN ({marks})",
            conn,
            params=[day, *ids],
        ).pivot(index="sid", columns="model_id", values="model_value")
        for model_id, targets in tagged.items():
            if model_id not in wide or not set(targets) <= set(wide.columns):
                log.warning(
                    "%s %s: neutralisation skipped (model or target missing)", day, model_id
                )
                continue
            scores = neutralise_scores(wide[model_id], wide[list(targets)])
            if scores is None:
                log.warning("%s %s: neutralisation fit unusable, raw scores kept", day, model_id)
                continue
            missing = int(wide.loc[scores.index, list(targets)].isna().any(axis=1).sum())
            if missing:
                log.info("%s %s: %d name(s) missing a target, mean used", day, model_id, missing)
            conn.executemany(
                "UPDATE models SET model_value = ? WHERE data_date = ? AND model_id = ? AND sid = ?",
                [(float(v), day, model_id, int(sid)) for sid, v in scores.items()],
            )


def compute_alpha_models(
    conn: sqlite3.Connection,
    alpha_models: dict,
    factors_data: dict,
) -> int:
    """Score composite models as a weighted sum of base model scores.

    Missing base models are neutral rather than renormalised away, then the score
    is shrunk by base-model coverage, matching the base-model treatment of
    missing but applicable factors.
    """
    rows = []
    for data_date, securities in factors_data.items():
        base_scores: dict = {}
        for sid, model_id, model_value in conn.execute(
            "SELECT sid, model_id, model_value FROM models "
            "WHERE data_date = ? AND is_composite = 0",
            (data_date,),
        ).fetchall():
            base_scores.setdefault(sid, {})[model_id] = model_value

        for model_name, model_info in alpha_models.items():
            model_id = model_info["model_id"]
            is_composite = int(model_info["is_composite"])
            weights = model_info["weights"]
            for security_id in securities:
                sid_scores = base_scores.get(security_id, {})
                score = 0.0
                valid_weight = 0.0
                applicable_weight = sum(weights.values())  # all base models apply to all names
                for base_model_id, weight in weights.items():
                    v = sid_scores.get(base_model_id)
                    if v is not None and not math.isnan(v):
                        score += v * weight
                        valid_weight += weight
                if valid_weight > 0:
                    coverage = valid_weight / applicable_weight
                    rows.append(
                        (
                            data_date,
                            model_id,
                            security_id,
                            (score / applicable_weight) * coverage,
                            is_composite,
                        )
                    )

    write_research_rows(
        conn,
        "models",
        ["data_date", "model_id", "sid", "model_value", "is_composite"],
        rows,
    )
    # No commit here — caller commits once after z-scores are written.
    return len(rows)


def compute_model_zscores(conn: sqlite3.Connection) -> None:
    """
    Add cross-sectional winsorized z-scores to model_value_z.
    Grouped by (data_date, model_id) so each snapshot's scores are normalised
    within their own peer group.
    """
    df = pd.read_sql_query("SELECT rowid, data_date, model_id, model_value FROM models", conn)
    df["model_value_z"] = df.groupby(["data_date", "model_id"])["model_value"].transform(
        winsorized_zscore
    )
    conn.executemany(
        "UPDATE models SET model_value_z = ? WHERE rowid = ?",
        df[["model_value_z", "rowid"]].itertuples(index=False, name=None),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute model scores from factor z-scores and write to models.db"
    )
    parser.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        action="append",
        dest="dates",
        help="Process a specific date (repeatable: --date D1 --date D2); default: all dates in factors.db",
    )
    parser.add_argument(
        "--clean", action="store_true", help="Drop and rebuild the models table before running"
    )
    args = parser.parse_args()
    references.pin_run()

    models = load_models_reference()
    base_models = get_base_models(models)
    alpha_models = get_alpha_models(models)
    factor_directions = load_factor_directions()
    factor_sector_types = load_factor_sector_types()

    log.info("Models to create : %s", list(models.keys()))
    log.info("Base models      : %s", list(base_models.keys()))
    log.info("Alpha models     : %s", list(alpha_models.keys()))

    log.info("Loading pre-computed z-scores from factors.db ...")
    factors_data = load_factors_zscores(date_filter=args.dates)
    dates = sorted(factors_data.keys())
    security_sector_types = {day: load_security_sector_types(day) for day in dates}
    log.info("Loaded z-scores for %d date(s): %s", len(dates), dates)
    for day in dates:
        _validate_sector_types(day, factors_data[day], security_sector_types[day])
    weight_sets = references.ReferenceStore().resolve_weight_sets(dates)
    log.info("Weight sets by date: %s", weight_sets)

    with get_db(MODELS_DB) as conn:
        setup_models_db(conn, clean=args.clean)
        if dates and not args.clean:
            placeholders = ",".join("?" * len(dates))
            conn.execute(f"DELETE FROM models WHERE data_date IN ({placeholders})", dates)
            log.info("Cleared existing model rows for %d date(s)", len(dates))

        n1 = n2 = 0
        for weight_set in sorted(set(weight_sets.values())):
            group = {d: factors_data[d] for d in dates if weight_sets[d] == weight_set}
            group_models = load_models_reference(as_of=min(group))
            log.info("=== Weight set %d: %d date(s) ===", weight_set, len(group))
            n1 += compute_base_models(
                conn,
                get_base_models(group_models),
                group,
                factor_directions,
                factor_sector_types,
                security_sector_types,
            )
            neutralise_base_models(conn, get_base_models(group_models), sorted(group))
            n2 += compute_alpha_models(conn, get_alpha_models(group_models), group)
        log.info("  %s base and %s alpha model records written", f"{n1:,}", f"{n2:,}")
        references.record_provenance(conn, "models", weight_sets)

        log.info("Computing cross-sectional z-scores for model scores ...")
        compute_model_zscores(conn)  # commits inside here

    log.info(
        "Done — %s total records | %d models × %d date(s)", f"{n1 + n2:,}", len(models), len(dates)
    )


if __name__ == "__main__":
    main()
