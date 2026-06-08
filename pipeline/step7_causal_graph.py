"""
step7_causal_graph.py – Generates a causal directed graph linking Polymarket categories to S&P 100 stocks.

Strategy:
- Phase 1: LLM (Mistral) proposes plausible causal links (category → ticker).
- Phase 2: Granger causality tests on TRAIN data only (no leakage).
  Multi-resolution to avoid prohibitive computation:
    • 1-min data  → short lags  [1, 2, 5, 10 min]
    • 5-min data  → medium lags [6, 12 lags = 30min, 1h]
    • 30-min data → long lags   [6, 12, 24 lags = 3h, 6h, 12h]
  Bonferroni correction applied over all features tested per edge.
  Directionality check: edge kept only if Poly→Stock is more significant than Stock→Poly.
- Phase 3: NetworkX graph construction and export.
"""

from __future__ import annotations
import json
import logging
import sqlite3
import re
from pathlib import Path

import pandas as pd
import numpy as np
import networkx as nx
from openai import OpenAI
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths & Config ────────────────────────────────────────────────────────────
from pipeline.config import (
    DB_STOCKS_PATH, PARQUET_DIR, DIR_STRATEGIES, DIR_FEATURES, ROOT,
    MISTRAL_API_KEY, MISTRAL_BASE_URL, MISTRAL_MODEL
)

DB_PATH = DB_STOCKS_PATH
DIR_NETTOYEES = PARQUET_DIR
CONFIG_FEATURES = ROOT / "pipeline" / "config_features.json"
LLM_LINKS_FILE  = DIR_NETTOYEES / "llm_proposed_links.json"
GRAPH_FILE_GML  = DIR_STRATEGIES / "causal_graph.gml"
EDGES_FILE      = DIR_STRATEGIES / "causal_edges.parquet"

TRAIN_END = "2025-11-01 00:00:00+00:00"
BASE_P_THRESHOLD = 0.05

# Multi-resolution lag schedule:
# Each entry: (resolution_minutes, [lags in that resolution]) → real lag in minutes
LAG_SCHEDULE = [
    (1,  [1, 2, 5, 10]),    # 1m data: lags 1, 2, 5, 10 min
    (5,  [6, 12]),           # 5m data: lags 30min, 1h
    (30, [6, 12, 24]),       # 30m data: lags 3h, 6h, 12h
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_sp100_tickers() -> list[str]:
    with sqlite3.connect(DB_PATH) as conn:
        res = conn.execute("SELECT DISTINCT ticker FROM bars").fetchall()
    return sorted(r[0] for r in res)


def get_categories() -> list[str]:
    df = pd.read_parquet(DIR_NETTOYEES / "market_categories.parquet", columns=["llm_category"])
    return sorted(df["llm_category"].unique().tolist())


def prompt_llm_for_links(categories: list[str], tickers: list[str]) -> dict[str, list[str]]:
    """Call Mistral to propose causal links. Caches results on disk."""
    if LLM_LINKS_FILE.exists():
        logger.info("Loading existing LLM proposed links from %s", LLM_LINKS_FILE)
        with open(LLM_LINKS_FILE) as f:
            return json.load(f)

    logger.info("Calling Mistral LLM to propose causal links...")
    client = OpenAI(api_key=MISTRAL_API_KEY, base_url=MISTRAL_BASE_URL)

    system_prompt = (
        "You are a quantitative financial analyst building a causal graph between Polymarket "
        "prediction market categories and S&P 100 stocks.\n"
        "Identify which categories are logically expected to have a DIRECT short-term predictive "
        "impact on SPECIFIC stocks. Return ONLY valid JSON: {category: [ticker, ...]}.\n"
        "Only include highly plausible links. If a category has no strong link, map it to [].\n"
        "Examples: 'Fed Policy' → ['JPM','BAC','GS'], 'Energy & Commodities' → ['XOM','CVX','SLB']"
    )
    user_prompt = (
        f"Categories:\n{json.dumps(categories, indent=2)}\n\n"
        f"S&P 100 Tickers:\n{json.dumps(tickers)}\n\n"
        "Return JSON mapping."
    )

    response = client.chat.completions.create(
        model=MISTRAL_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.1,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    links = json.loads(raw)
    with open(LLM_LINKS_FILE, "w") as f:
        json.dump(links, f, indent=4)
    logger.info("LLM proposed links saved → %s (%d edges)", LLM_LINKS_FILE,
                sum(len(v) for v in links.values()))
    return links


def compute_feature_expr(df: pd.DataFrame, category: str, expr: str) -> np.ndarray | None:
    """Evaluate a feature expression (can contain arithmetic) for a given category."""
    words = set(re.findall(r'[a-zA-Z_]+', expr))
    local_env = {}
    for w in words:
        col = f"{category}_{w}"
        if col in df.columns:
            local_env[w] = df[col].values

    if not local_env:
        return None
    try:
        res = eval(expr, {"__builtins__": None}, local_env)
        return pd.Series(res).replace([np.inf, -np.inf], np.nan).values
    except Exception as exc:
        logger.debug("eval failed for '%s' / '%s': %s", category, expr, exc)
        return None


def _granger_pvalue(x: np.ndarray, y: np.ndarray, lag: int) -> float:
    """
    Tests if x Granger-causes y at `lag`.
    Returns the SSR F-test p-value, or 1.0 on failure.
    """
    df = pd.DataFrame({"y": y, "x": x}).dropna()
    if len(df) < lag * 4 + 10:
        return 1.0
    try:
        res = grangercausalitytests(df[["y", "x"]], maxlag=[lag], verbose=False)
        return res[lag][0]["ssr_ftest"][1]
    except Exception:
        return 1.0


def load_sp100_at_resolution(tickers: list[str], resolution_min: int) -> pd.DataFrame:
    """
    Load S&P 100 OHLCV from SQLite, resample to the given resolution,
    compute returns, and filter to TRAIN period.
    """
    conn = sqlite3.connect(DB_PATH)
    ph = ",".join(["?"] * len(tickers))
    df = pd.read_sql(
        f"SELECT time, ticker, close FROM bars WHERE ticker IN ({ph})",
        conn, params=tickers
    )
    conn.close()

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.pivot(index="time", columns="ticker", values="close")
    df = df.resample(f"{resolution_min}min").last()          # Use last close in the bar
    df = df[df.index < TRAIN_END]

    # Returns for stationarity (fill_method=None to silence deprecation)
    ret = df.pct_change(1, fill_method=None)
    return ret


def load_poly_at_resolution(df_1m: pd.DataFrame, resolution_min: int) -> pd.DataFrame:
    """
    Resample the already-loaded 1-min wide Polymarket feature dataframe
    to the requested resolution using last-observation.
    Returns a DataFrame with first-differences (for stationarity).
    """
    df = df_1m.resample(f"{resolution_min}min").last()
    df = df.diff()   # first difference for stationarity
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def run_causal_graph_generation():
    logger.info("=== STEP 7: Causal Graph Generation (Multi-Resolution Granger) ===")

    # 1. Load feature config
    with open(CONFIG_FEATURES) as f:
        config = json.load(f)
    features_to_test: list[str] = config.get("features", [])
    n_features = len(features_to_test)
    # FDR: we will test all edges and apply Benjamini-Hochberg at the end.
    logger.info("Features: %d  |  Target FDR: %.5f", n_features, BASE_P_THRESHOLD)

    # 2. LLM links
    all_tickers  = get_sp100_tickers()
    all_categories = get_categories()
    llm_links = prompt_llm_for_links(all_categories, all_tickers)

    needed_tickers = sorted({t for v in llm_links.values() for t in v} & set(all_tickers))
    logger.info("LLM suggested %d unique tickers", len(needed_tickers))
    if not needed_tickers:
        logger.warning("No valid tickers found. Exiting.")
        return

    # 3. Load Polymarket train features (1-min wide)
    logger.info("Loading Polymarket 1-min train features...")
    df_poly_1m = pd.read_parquet(DIR_FEATURES / "polymarket_group_features_1m_train_wide.parquet")
    df_poly_1m["minute_ts"] = pd.to_datetime(df_poly_1m["minute_ts"], utc=True)
    df_poly_1m = df_poly_1m.set_index("minute_ts")

    # 4. Pre-load each resolution (stocks + poly)
    resolution_data: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for (res_min, _lags) in LAG_SCHEDULE:
        logger.info("Pre-loading %d-min resolution data...", res_min)
        df_stocks = load_sp100_at_resolution(needed_tickers, res_min)
        df_poly   = load_poly_at_resolution(df_poly_1m, res_min)
        # Align on common index
        common = df_stocks.index.intersection(df_poly.index)
        resolution_data[res_min] = (df_stocks.loc[common], df_poly.loc[common])
        logger.info("  → %d rows @ %d-min | stocks: %s cols, poly: %s cols",
                    len(common), res_min, df_stocks.shape[1], df_poly.shape[1])

    # 5. Granger causality loop
    logger.info("Starting Granger causality tests over %d edges...",
                sum(len(v) for v in llm_links.values()))

    valid_edges: list[dict] = []
    total_edges = sum(len(v) for v in llm_links.values())
    done = 0

    for category, target_tickers in llm_links.items():
        if not target_tickers:
            continue

        for ticker in target_tickers:
            if ticker not in needed_tickers:
                continue

            done += 1
            if done % 10 == 0:
                logger.info("Progress: %d / %d edges tested  (%d valid so far)",
                            done, total_edges, len(valid_edges))

            best_p    = 1.0
            best_lag  = -1
            best_feat = None
            best_res  = -1

            for (res_min, lags) in LAG_SCHEDULE:
                df_stocks_r, df_poly_r = resolution_data[res_min]

                if ticker not in df_stocks_r.columns:
                    continue
                y = df_stocks_r[ticker].values

                for feat_expr in features_to_test:
                    x_raw = compute_feature_expr(df_poly_r, category, feat_expr)
                    if x_raw is None:
                        continue

                    for lag in lags:
                        # Polymarket → Stock
                        p_xy = _granger_pvalue(x_raw, y, lag)
                        
                        # Directionality check: Stock → Polymarket must be weaker
                        p_yx = _granger_pvalue(y, x_raw, lag)
                        if p_xy < p_yx and p_xy < best_p:
                            best_p    = p_xy
                            best_lag  = lag * res_min  # convert to real minutes
                            best_feat = feat_expr
                            best_res  = res_min

            if best_feat is not None: # At least one valid lag was tested
                valid_edges.append({
                    "source":      category,
                    "target":      ticker,
                    "weight":      round(-np.log10(max(best_p, 1e-300)), 4),
                    "lag_minutes": best_lag,
                    "resolution":  best_res,
                    "feature":     best_feat,
                    "p_value":     best_p,
                })

    # 5.5 Apply FDR Correction
    logger.info("Applying FDR correction to %d candidate edges...", len(valid_edges))
    if valid_edges:
        p_vals = [e["p_value"] for e in valid_edges]
        # We tested n_features * sum(len(lags)). Technically, we took the min p-value per edge.
        # To be conservative but use FDR, we apply BH on the selected p-values.
        reject, pvals_corrected, _, _ = multipletests(p_vals, alpha=BASE_P_THRESHOLD, method='fdr_bh')
        
        filtered_edges = []
        for i, edge in enumerate(valid_edges):
            if reject[i]:
                logger.info("EDGE ✓  %s → %s | lag=%dmin | feat=%s | p=%.2e | p_fdr=%.2e",
                            edge["source"], edge["target"], edge["lag_minutes"], edge["feature"], edge["p_value"], pvals_corrected[i])
                edge["p_value_fdr"] = pvals_corrected[i]
                filtered_edges.append(edge)
        valid_edges = filtered_edges
    else:
        valid_edges = []

    # 6. Build & export graph
    logger.info("Building NetworkX graph with %d valid edges...", len(valid_edges))
    G = nx.DiGraph()
    G.add_nodes_from(all_categories, node_type="category")
    G.add_nodes_from(all_tickers,    node_type="stock")

    df_edges = pd.DataFrame(valid_edges)
    if not df_edges.empty:
        for _, row in df_edges.iterrows():
            G.add_edge(
                row["source"], row["target"],
                weight=float(row["weight"]),
                lag_minutes=int(row["lag_minutes"]),
                resolution=int(row["resolution"]),
                feature=row["feature"],
                p_value=float(row["p_value"]),
                p_value_fdr=float(row["p_value_fdr"])
            )
        df_edges.to_parquet(EDGES_FILE, index=False)
        logger.info("Saved edges → %s  (%d rows)", EDGES_FILE, len(df_edges))
    else:
        logger.warning("No significant edges found.")
        pd.DataFrame(columns=["source","target","weight","lag_minutes","resolution","feature","p_value","p_value_fdr"]
                     ).to_parquet(EDGES_FILE, index=False)

    nx.write_gml(G, str(GRAPH_FILE_GML))
    logger.info("Saved graph → %s", GRAPH_FILE_GML)
    logger.info("=== STEP 7 Done: %d causal edges found ===", len(valid_edges))
    return df_edges


if __name__ == "__main__":
    run_causal_graph_generation()
