"""
run_pipeline.py – Orchestrateur principal du pipeline Polymarket.

Exécution :
    python run_pipeline.py [--rebuild]   # --rebuild force la re-lecture du SQLite

Sorties :
    Donnees_Netoyees/audit_report.json
    Donnees_Netoyees/funnel_attrition.json
    Donnees_Netoyees/distribution_report.json
    Donnees_Netoyees/concentration_report.json
    Donnees_Netoyees/per_market_usable.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# ── Add parent to path if run directly ───────────────────────────────────────
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from pipeline.utils       import setup_logging
from pipeline.config      import RESULTS_DIR, FunnelConfig, LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT
from pipeline.db_loader   import load_all_tables
from pipeline.step1_audit import map_and_audit_database
from pipeline.step2_funnel import apply_usability_funnel
from pipeline.step3_distributions import compute_market_distributions
from pipeline.step4_concentration import analyze_market_concentration
from pipeline.step5_b_market_polarity import run_polarity_labeling
from pipeline.step6_features import run_features_generation
from pipeline.step7_causal_graph import run_causal_graph_generation

logger = logging.getLogger(__name__)


# ── JSON serialisation helpers ────────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    """Serialize numpy scalars and pandas Timestamps to Python natives."""
    def default(self, obj):
        import numpy as np
        import pandas as pd
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp,)):
            return str(obj)
        return super().default(obj)


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, cls=_NumpyEncoder, indent=2, ensure_ascii=False)
    logger.info("Saved → %s  (%.1f KB)", path.name, path.stat().st_size / 1024)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(rebuild: bool = False) -> None:
    setup_logging(LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT)
    t_start = time.time()

    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║   POLYMARKET ANALYSIS PIPELINE – START               ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading data tables …")
    tables = load_all_tables(force_rebuild=rebuild)

    df_markets   = tables["market"]
    df_bars      = tables["bars"]
    df_token     = tables["token_outcome"]
    df_market_tag = tables["market_tag"]

    # ── STEP 1 : Audit ────────────────────────────────────────────────────────
    audit_report, per_market_raw = map_and_audit_database(
        df_markets, df_bars, df_token, df_market_tag
    )
    _save_json(audit_report, RESULTS_DIR / "audit_report.json")

    # ── STEP 2 : Funnel ───────────────────────────────────────────────────────
    cfg = FunnelConfig()
    df_usable_mkts, df_usable_bars, attrition = apply_usability_funnel(
        df_markets, df_bars, df_token,
        tables["filter_tag"], df_market_tag,
        per_market_raw, cfg
    )
    _save_json({"attrition": attrition}, RESULTS_DIR / "funnel_attrition.json")
    logger.info("Usable markets: %d", len(df_usable_mkts))
    logger.info("Usable bars:    %d", len(df_usable_bars))

    # ── STEP 3 : Distributions ────────────────────────────────────────────────
    dist_report = compute_market_distributions(df_usable_mkts, df_usable_bars)
    per_market_df = dist_report.pop("_per_market_df")  # remove DataFrame before JSON
    _save_json(dist_report, RESULTS_DIR / "distribution_report.json")

    # Save per-market table as Parquet for downstream use
    pm_path = RESULTS_DIR / "per_market_usable.parquet"
    per_market_df.to_parquet(str(pm_path), index=False)
    logger.info("Saved per-market table → %s", pm_path.name)

    # Save usable 1-min price bars as Parquet for downstream strategy backtesting
    bars_path = RESULTS_DIR / "trade_price_1m_usable.parquet"
    df_usable_bars.to_parquet(str(bars_path), index=False)
    logger.info("Saved usable 1-min bars → %s", bars_path.name)

    # ── STEP 4 : Concentration ────────────────────────────────────────────────
    conc_report = analyze_market_concentration(
        df_usable_mkts, df_usable_bars, df_market_tag, per_market_df
    )
    _save_json(conc_report, RESULTS_DIR / "concentration_report.json")

    # ── STEP 5b : Market Polarity Sentiment ───────────────────────────────────
    run_polarity_labeling()

    # ── STEP 6 : Advanced Category Features ───────────────────────────────────
    run_features_generation()

    # ── STEP 7 : Causal Graph Generation ──────────────────────────────────────
    run_causal_graph_generation()

    elapsed = time.time() - t_start
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PIPELINE TERMINÉ en %.1fs                          ║", elapsed)
    logger.info("╚══════════════════════════════════════════════════════╝")

    # Summary table
    print("\n" + "═" * 60)
    print("RÉSUMÉ DU PIPELINE")
    print("═" * 60)
    print(f"  Marchés total (base brute) :  {audit_report['overview']['n_markets_unique']:>8,}")
    print(f"  Marchés exploitables (step2): {len(df_usable_mkts):>8,}  "
          f"({len(df_usable_mkts)/audit_report['overview']['n_markets_unique']*100:.1f}%)")
    print(f"  Barres 1-min exploitables :   {len(df_usable_bars):>8,}")
    print()
    print("  ENTONNOIR D'ATTRITION :")
    for step in attrition:
        print(f"    [{step['step']}] {step['label']:<40s}  "
              f"{step['n_after']:>6,}  (−{step['pct_removed']:.1f}%)")
    print()
    print(f"  Concentration volume (Gini) : {conc_report['market_concentration']['gini_volume']:.4f}")
    print(f"  Top-1% marchés capte        : {conc_report['market_concentration']['top01_pct_volume']:.1f}% du volume")
    print("═" * 60)

    return {
        "audit":        audit_report,
        "attrition":    attrition,
        "distributions": dist_report,
        "concentration": conc_report,
        "df_usable_markets": df_usable_mkts,
        "df_usable_bars":    df_usable_bars,
        "per_market":        per_market_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Polymarket Analysis Pipeline")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild of Parquet cache from SQLite"
    )
    args = parser.parse_args()
    main(rebuild=args.rebuild)
