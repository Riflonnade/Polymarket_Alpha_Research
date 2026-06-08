import logging
import time
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re
import matplotlib.colors as mcolors

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
from pipeline.config import DB_STOCKS_PATH, DB_QUOTES_PATH, DIR_STRATEGIES, DIR_FEATURES

DB_PATH = DB_STOCKS_PATH
DB_QUOTES = DB_QUOTES_PATH
EDGES_FILE = DIR_STRATEGIES / "causal_edges.parquet"
TRAIN_END = "2025-11-01 00:00:00+00:00"
RESAMPLE_FREQ = "15min"

def compute_feature_expr(df: pd.DataFrame, category: str, expr: str) -> pd.Series:
    words = set(re.findall(r'[a-zA-Z_]+', expr))
    local_env = {}
    for w in words:
        col = f"{category}_{w}"
        if col in df.columns:
            local_env[w] = df[col].values
    if not local_env:
        return pd.Series(np.nan, index=df.index)
    try:
        res = eval(expr, {"__builtins__": None}, local_env)
        return pd.Series(res, index=df.index).replace([np.inf, -np.inf], np.nan)
    except Exception as exc:
        return pd.Series(np.nan, index=df.index)

def load_resampled_stocks(tickers: list, start=None, end=None) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    ph = ",".join(["?"] * len(tickers))
    query = f"SELECT time, ticker, close FROM bars WHERE ticker IN ({ph})"
    df = pd.read_sql(query, conn, params=tickers)
    conn.close()
    
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.pivot(index="time", columns="ticker", values="close")
    df = df.resample(RESAMPLE_FREQ).last()
    
    if start:
        df = df[df.index >= start]
    if end:
        df = df[df.index < end]
        
    return df.pct_change(1, fill_method=None)

def load_quotes() -> pd.DataFrame:
    if not DB_QUOTES.exists():
        logger.warning("Quote database not found — using flat cost instead.")
        return pd.DataFrame()
    logger.info("Loading Q4 2025 quotes ...")
    conn = sqlite3.connect(str(DB_QUOTES))
    df = pd.read_sql("SELECT time, ticker, bid_price, ask_price FROM quote_1m", conn)
    conn.close()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index(["time", "ticker"]).sort_index()
    logger.info("  Quotes loaded: %d rows", len(df))
    return df

def compute_spread_costs(weights: pd.DataFrame, df_quotes: pd.DataFrame) -> pd.Series:
    dW = weights.diff().fillna(0)
    if df_quotes.empty:
        return dW.abs().sum(axis=1) * 0.00015
    
    df_hs = df_quotes.copy()
    mid = (df_hs["ask_price"] + df_hs["bid_price"]) / 2
    df_hs["half_spread"] = (df_hs["ask_price"] - df_hs["bid_price"]) / (2 * mid)
    
    hs_wide = df_hs[["half_spread"]].reset_index().pivot_table(
        index="time", columns="ticker", values="half_spread", aggfunc="last"
    )
    
    hs_aligned = hs_wide.reindex(index=weights.index, columns=weights.columns)
    median_spread = hs_aligned.stack().median()
    if pd.isna(median_spread):
        median_spread = 0.000158
    hs_aligned = hs_aligned.fillna(median_spread)
    
    spread_cost = (dW.abs() * hs_aligned).sum(axis=1)
    return spread_cost

def simulate(df_poly, df_stocks, edges_df, stats_x, regime_thresholds, signs, z_long, z_short, df_quotes, scaling_factor=0.5, delta_z=None, hs_aligned=None):
    common_idx = df_poly.index.intersection(df_stocks.index)
    df_poly_sim = df_poly.loc[common_idx]
    df_stocks_sim = df_stocks.loc[common_idx]
    
    tickers = edges_df["target"].unique().tolist()
    
    if delta_z is None:
        delta_z = {}
        for cat in edges_df["source"].unique():
            cat_edges = edges_df[edges_df["source"] == cat]
            for feat in cat_edges["feature"].unique():
                x_raw = compute_feature_expr(df_poly_sim, cat, feat)
                x_diff = x_raw.diff().fillna(0)
                rolling_std = x_diff.rolling(8).std().fillna(0)
                regime_mask = rolling_std >= regime_thresholds[(cat, feat)]
                
                mu = stats_x[(cat, feat)]["mu"]
                sigma = stats_x[(cat, feat)]["std"]
                
                z_score = (x_diff - mu) / sigma
                z_score.loc[~regime_mask] = 0.0
                delta_z[(cat, feat)] = z_score
            
    df_signals = pd.DataFrame(0.0, index=common_idx, columns=tickers)
    h_S = {}
    
    for tick, group in edges_df.groupby("target"):
        tick_signal = pd.Series(0.0, index=common_idx)
        sum_w_l = 0.0
        sum_w = 0.0
        for _, row in group.iterrows():
            cat = row["source"]
            feat = row["feature"]
            w = row["weight"]
            l = int(row["lag_minutes"] // 15)
            sign_beta = signs[(cat, tick, feat)]
            tick_signal += sign_beta * w * delta_z[(cat, feat)]
            sum_w_l += w * l
            sum_w += w
        df_signals[tick] = tick_signal
        h_S[tick] = int(sum_w_l / sum_w) if sum_w > 0 else 1

    portfolio_weights = pd.DataFrame(0.0, index=common_idx, columns=tickers)
    
    for tick in tickers:
        h = max(1, h_S[tick])
        sig = df_signals[tick]
        
        entry_long = sig > z_long
        entry_short = sig < -z_short
        
        w_out = pd.Series(0.0, index=common_idx)
        w_out[entry_long] = sig[entry_long] * scaling_factor
        w_out[entry_short] = sig[entry_short] * scaling_factor
        w_out = w_out.clip(-1.0, 1.0)
        
        if h > 1:
            w_out = w_out.replace(0, np.nan).ffill(limit=h-1).fillna(0)
        
        portfolio_weights[tick] = w_out
        
    alloc_per_stock = 1.0 / len(tickers)
    portfolio_weights = portfolio_weights * alloc_per_stock
    
    if hs_aligned is None:
        t_costs = compute_spread_costs(portfolio_weights, df_quotes)
    else:
        dW = portfolio_weights.diff().fillna(0)
        t_costs = (dW.abs() * hs_aligned).sum(axis=1)
    
    strategy_gross_returns = (portfolio_weights.shift(1) * df_stocks_sim).sum(axis=1).fillna(0.0)
    strategy_net_returns = strategy_gross_returns - t_costs
    
    return strategy_net_returns.cumsum(), strategy_gross_returns.cumsum(), portfolio_weights

def run_backtest():
    logger.info("=== STEP 8: Causal Trading Simulator (Macro & Non-Linear) ===")
    
    if not EDGES_FILE.exists():
        logger.error("Causal edges file not found.")
        return
    
    edges_df = pd.read_parquet(EDGES_FILE)
    edges_df = edges_df[edges_df["p_value_fdr"] < 0.0001].copy()
    
    if edges_df.empty:
        logger.warning("No causal edges available for trading.")
        return
    
    tickers = edges_df["target"].unique().tolist()
    
    logger.info("Loading Train Data...")
    df_poly_train = pd.read_parquet(DIR_FEATURES / "polymarket_group_features_1m_train_wide.parquet")
    df_poly_train["minute_ts"] = pd.to_datetime(df_poly_train["minute_ts"], utc=True)
    df_poly_train = df_poly_train.set_index("minute_ts").resample(RESAMPLE_FREQ).last()
    
    df_stocks_train = load_resampled_stocks(tickers, end=TRAIN_END)
    df_quotes = load_quotes()
    
    logger.info("Computing Regime thresholds and normalizations on Train Data...")
    stats_x = {}
    regime_thresholds = {}
    signs = {}
    
    for cat in edges_df["source"].unique():
        cat_edges = edges_df[edges_df["source"] == cat]
        for feat in cat_edges["feature"].unique():
            x_raw = compute_feature_expr(df_poly_train, cat, feat)
            x_diff = x_raw.diff()
            
            rolling_std = x_diff.rolling(8).std()
            q75 = rolling_std.quantile(0.75)
            if pd.isna(q75) or q75 == 0:
                q75 = 1e-8
                
            stats_x[(cat, feat)] = {
                "mu": x_diff.mean(),
                "std": x_diff.std() if x_diff.std() > 1e-8 else 1.0
            }
            regime_thresholds[(cat, feat)] = q75
            
    for idx, row in edges_df.iterrows():
        cat = row["source"]
        tick = row["target"]
        lag = int(row["lag_minutes"] // 15)
        feat = row["feature"]
        
        x_raw = compute_feature_expr(df_poly_train, cat, feat)
        x_diff = x_raw.diff()
        x_shifted = x_diff.shift(lag)
        
        common = x_shifted.dropna().index.intersection(df_stocks_train[tick].dropna().index)
        if len(common) > 10:
            corr = np.corrcoef(x_shifted.loc[common], df_stocks_train.loc[common, tick])[0, 1]
            sign_beta = 1 if corr >= 0 else -1
        else:
            sign_beta = 1
        signs[(cat, tick, feat)] = sign_beta

    # Pre-align spreads for fast loop
    logger.info("Pre-aligning transaction spreads...")
    if not df_quotes.empty:
        df_hs = df_quotes.copy()
        mid = (df_hs["ask_price"] + df_hs["bid_price"]) / 2
        df_hs["half_spread"] = (df_hs["ask_price"] - df_hs["bid_price"]) / (2 * mid)
        hs_wide = df_hs[["half_spread"]].reset_index().pivot_table(
            index="time", columns="ticker", values="half_spread", aggfunc="last"
        )
        common_idx = df_poly_train.index.intersection(df_stocks_train.index)
        hs_aligned_train = hs_wide.reindex(index=common_idx, columns=tickers)
        median_spread = hs_aligned_train.stack().median()
        if pd.isna(median_spread):
            median_spread = 0.000158
        hs_aligned_train = hs_aligned_train.fillna(median_spread)
    else:
        common_idx = df_poly_train.index.intersection(df_stocks_train.index)
        hs_aligned_train = pd.DataFrame(0.000158, index=common_idx, columns=tickers)

    # Pre-calculate delta_z for fast loop
    logger.info("Computing cached delta_z for grid search...")
    delta_z_train = {}
    for cat in edges_df["source"].unique():
        cat_edges = edges_df[edges_df["source"] == cat]
        for feat in cat_edges["feature"].unique():
            x_raw = compute_feature_expr(df_poly_train, cat, feat)
            x_diff = x_raw.diff().fillna(0)
            rolling_std = x_diff.rolling(8).std().fillna(0)
            regime_mask = rolling_std >= regime_thresholds[(cat, feat)]
            
            mu = stats_x[(cat, feat)]["mu"]
            sigma = stats_x[(cat, feat)]["std"]
            
            z_score = (x_diff - mu) / sigma
            z_score.loc[~regime_mask] = 0.0
            delta_z_train[(cat, feat)] = z_score

    logger.info("Optimizing Z-Score thresholds (2D) on Train Data...")
    z1_candidates = np.arange(2.0, 21.0, 1.0)
    z2_candidates = np.arange(2.0, 21.0, 1.0)
    
    results_net = np.zeros((len(z1_candidates), len(z2_candidates)))
    results_gross = np.zeros((len(z1_candidates), len(z2_candidates)))
    
    days = (df_stocks_train.index[-1] - df_stocks_train.index[0]).days
    annual_factor = 365.25 / max(days, 1)
    
    for idx_z1, z1 in enumerate(z1_candidates):
        for idx_z2, z2 in enumerate(z2_candidates):
            net_ret, gross_ret, _ = simulate(
                df_poly_train, df_stocks_train, edges_df, stats_x, regime_thresholds, signs, 
                z1, z2, df_quotes, delta_z=delta_z_train, hs_aligned=hs_aligned_train
            )
            results_net[idx_z1, idx_z2] = net_ret.iloc[-1] * annual_factor
            results_gross[idx_z1, idx_z2] = gross_ret.iloc[-1] * annual_factor
            
    opt_net_idx = np.unravel_index(np.argmax(results_net), results_net.shape)
    optimal_z = z1_candidates[opt_net_idx[0]]
    opt_z_short = z2_candidates[opt_net_idx[1]]
    opt_net_val = results_net[opt_net_idx]
    asymmetric_short_penalty = opt_z_short - optimal_z
    
    opt_gross_idx = np.unravel_index(np.argmax(results_gross), results_gross.shape)
    opt_gross_z1 = z1_candidates[opt_gross_idx[0]]
    opt_gross_z2 = z2_candidates[opt_gross_idx[1]]
    opt_gross_val = results_gross[opt_gross_idx]
    
    logger.info(f"Optimal Gross Z_Long={opt_gross_z1:.2f}, Z_Short={opt_gross_z2:.2f}")
    logger.info(f"Optimal Net Z_Long*={optimal_z:.2f}, Z_Short*={opt_z_short:.2f} (Penalty: {asymmetric_short_penalty:+.2f})")
    
    calibration = {
        "optimal_z": float(optimal_z),
        "p_value_threshold": 0.0001,
        "resample_freq": RESAMPLE_FREQ,
        "scaling_factor": 0.5,
        "asymmetric_short_penalty": float(asymmetric_short_penalty),
        "stats_x": {
            f"{cat}|||{feat}": {"mu": float(v["mu"]), "std": float(v["std"])}
            for (cat, feat), v in stats_x.items()
        },
        "regime_thresholds": {
            f"{cat}|||{feat}": float(v)
            for (cat, feat), v in regime_thresholds.items()
        },
        "signs": {
            f"{cat}|||{tick}|||{feat}": int(v)
            for (cat, tick, feat), v in signs.items()
        },
    }
    calib_path = DIR_STRATEGIES / "calibration_strat1.json"
    with open(calib_path, "w") as f:
        json.dump(calibration, f, indent=2)
    logger.info(f"Calibration parameters saved → {calib_path}")
    
    # Plot 2D Heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), dpi=100)
    
    df_gross = pd.DataFrame(results_gross * 100, index=[f"{z:.0f}" for z in z1_candidates], 
                            columns=[f"{z:.0f}" for z in z2_candidates])
    sns.heatmap(df_gross, annot=True, fmt=".2f", cmap='RdYlGn', center=0, 
                cbar_kws={'label': 'Retour Brut Annualisé (%)'}, ax=ax1, linewidths=0.5)
    ax1.add_patch(plt.Rectangle((opt_gross_idx[1], opt_gross_idx[0]), 1, 1, fill=False, edgecolor='blue', lw=4))
    ax1.set_title(f"🔵 RENDEMENT BRUT (Sans spread)\nOptimum: Z_1={opt_gross_z1:.0f}, Z_2={opt_gross_z2:.0f} (Rendement: {opt_gross_val*100:+.2f}%)", fontweight='bold', pad=12)
    ax1.set_ylabel('Seuil Long Z_1')
    ax1.set_xlabel('Seuil Short Z_2')
    
    df_net = pd.DataFrame(results_net * 100, index=[f"{z:.0f}" for z in z1_candidates], 
                          columns=[f"{z:.0f}" for z in z2_candidates])
    sns.heatmap(df_net, annot=True, fmt=".2f", cmap='RdYlGn', center=0, 
                cbar_kws={'label': 'Retour Net Annualisé (%)'}, ax=ax2, linewidths=0.5)
    ax2.add_patch(plt.Rectangle((opt_net_idx[1], opt_net_idx[0]), 1, 1, fill=False, edgecolor='black', lw=4))
    ax2.set_title(f"🟢 RENDEMENT NET (Spreads réels)\nOptimum: Z_1*={optimal_z:.0f}, Z_2*={opt_z_short:.0f} (Rendement: {opt_net_val*100:+.2f}%)", fontweight='bold', pad=12)
    ax2.set_ylabel('Seuil Long Z_1')
    ax2.set_xlabel('Seuil Short Z_2')
    
    plt.suptitle('🗺️ Calibration Large (Z de 2 à 20) : Rendement Brut vs Net (Spreads réels)', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plot_path_heatmap = DIR_STRATEGIES / "zscore_2d_heatmap_optimization.png"
    plt.savefig(plot_path_heatmap, dpi=300)
    plt.close()
    
    logger.info(f"Optimization heatmap saved to {plot_path_heatmap}")
    
    # 4. Simulation on Test Data
    logger.info("Loading Test Data...")
    df_poly_test = pd.read_parquet(DIR_FEATURES / "polymarket_group_features_1m_test_wide.parquet")
    df_poly_test["minute_ts"] = pd.to_datetime(df_poly_test["minute_ts"], utc=True)
    df_poly_test = df_poly_test.set_index("minute_ts").resample(RESAMPLE_FREQ).last()
    
    df_stocks_test = load_resampled_stocks(tickers, start=TRAIN_END)
    
    logger.info(f"Running Simulation on Test Set with optimal Z={optimal_z:.2f}...")
    cum_pnl_net, cum_pnl_gross, portfolio_weights = simulate(df_poly_test, df_stocks_test, edges_df, stats_x, regime_thresholds, signs, optimal_z, opt_z_short, df_quotes)
    
    weight_changes = portfolio_weights.diff().fillna(0.0).abs()
    weight_changes_count = (weight_changes.sum(axis=1) > 1e-6).sum()
    
    logger.info(f"Simulation completed. Matrix W_t changed {weight_changes_count} times.")
    
    test_days = (df_stocks_test.index[-1] - df_stocks_test.index[0]).days
    test_annual_factor = 365.25 / max(test_days, 1)
    
    ann_test_gross = cum_pnl_gross.iloc[-1] * test_annual_factor
    ann_test_net = cum_pnl_net.iloc[-1] * test_annual_factor
    
    logger.info(f"Gross Cumulative Return: {cum_pnl_gross.iloc[-1]:.4f} (Annualized: {ann_test_gross:.4f})")
    logger.info(f"Net Cumulative Return (with TC): {cum_pnl_net.iloc[-1]:.4f} (Annualized: {ann_test_net:.4f})")
    
    # 5. Plot Stacked Area Chart
    logger.info("Generating Stacked Area Chart...")
    plot_weights = portfolio_weights.resample('1D').mean()
    plot_weights = plot_weights.loc[:, (plot_weights != 0).any(axis=0)]
    
    if not plot_weights.empty:
        fig, ax = plt.subplots(figsize=(15, 7))
        pos_weights = plot_weights.clip(lower=0)
        neg_weights = plot_weights.clip(upper=0)
        cmap = plt.get_cmap('tab20')
        colors = cmap(np.linspace(0, 1, len(plot_weights.columns)))
        
        ax.stackplot(plot_weights.index, pos_weights.T, labels=plot_weights.columns, colors=colors, baseline='zero')
        ax.stackplot(plot_weights.index, neg_weights.T, colors=colors, baseline='zero')
        
        ax.axhline(0, color='black', linewidth=1)
        ax.set_title("Portfolio Weights Evolution ($W_t$) - Macro Regime", fontsize=14)
        ax.set_ylabel("Allocated Weight (Proportion)")
        ax.set_xlabel("Date")
        
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1), ncol=2)
        
        plt.tight_layout()
        plot_path = DIR_STRATEGIES / "portfolio_weights_macro.png"
        plt.savefig(plot_path, dpi=300)
        logger.info(f"Plot saved to {plot_path}")
        
    metrics = {
        "Weight Changes": int(weight_changes_count),
        "Gross Return": float(cum_pnl_gross.iloc[-1]),
        "Net Return": float(cum_pnl_net.iloc[-1]),
        "Optimal Z-Score": float(optimal_z)
    }
    with open(DIR_STRATEGIES / "backtest_metrics_macro.json", "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    run_backtest()
