"""
generate_plots.py – Génère toutes les figures du rapport Jour 1.

Figures produites dans Rapport_J1/figures/ :
  fig1_missing_data.pdf      – Heatmap taux de valeurs manquantes
  fig2_bet_types.pdf         – Distribution des types de paris
  fig3_volume_spread.pdf     – Scatter Volume vs Spread (filtre liquidité)
  fig4_trades_dt.pdf         – Log-log Trades vs Δt (filtre activité)
  fig5_semantic.pdf          – Stacked bar sémantique (conservé vs rejeté)
  fig6_funnel_waterfall.pdf  – Waterfall / Funnel d'attrition
  fig7_keywords.pdf          – Bar charts des top mots-clés (Keep vs Reject)

Exécution :
    python3 -m pipeline.generate_plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
RESULTS    = ROOT / "Donnees_Netoyees"
FIG_DIR    = ROOT / "Rapport_J1" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.35,
    "grid.linestyle":     "--",
    "figure.dpi":         150,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.15,
})

# Colour palette
C_BLUE   = "#2563EB"
C_RED    = "#DC2626"
C_GREEN  = "#16A34A"
C_ORANGE = "#EA580C"
C_GRAY   = "#64748B"
C_LIGHT  = "#CBD5E1"


# ── Loaders ────────────────────────────────────────────────────────────────────

def _load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(str(RESULTS / f"{name}.parquet"))

def _load_json(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        return {}
    return json.loads(p.read_text())


# ──────────────────────────────────────────────────────────────────────────────
# FIG 1 – Missing data heatmap
# ──────────────────────────────────────────────────────────────────────────────

def fig1_missing_data() -> Path:
    """
    Montre que les colonnes utiles ne contiennent aucune valeur manquante.
    Argument: on ne supprime aucune colonne car la base est propre.
    """
    tables = {
        "market":          _load_parquet("market"),
        "token\\_outcome": _load_parquet("token_outcome"),
        "trade\\_price":   _load_parquet("trade_price_1m"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Missing value rates by column and by table",
                 fontsize=13, fontweight="bold", y=1.01)

    all_max_pct = 0.0
    bars_data   = []

    for ax, (tname, df) in zip(axes, tables.items()):
        total = len(df)
        missing_pct = (df.isnull().sum() / total * 100).sort_values(ascending=True)
        # Clean column names for display
        cols = [c.replace("_", "\\_") for c in missing_pct.index]
        vals = missing_pct.values
        all_max_pct = max(all_max_pct, vals.max())

        colors = [C_RED if v > 0 else C_GREEN for v in vals]
        bars = ax.barh(cols, vals, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(tname)
        ax.set_xlabel("Missing values (%)")
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
        bars_data.append((ax, vals))

    # Uniform x-axis across subplots; if all zero, force small range
    x_max = max(all_max_pct * 1.2, 1.0)
    for ax, vals in bars_data:
        ax.set_xlim(0, x_max)
        # Annotate zero bars explicitly
        for i, v in enumerate(vals):
            label = f"{v:.2f}%" if v > 0 else "0 %"
            ax.text(max(v + 0.02, 0.05), i, label, va="center",
                    fontsize=8.5, color=C_RED if v > 0 else C_GREEN)

    # Legend
    handles = [
        mpatches.Patch(color=C_GREEN, label="0 % missing"),
        mpatches.Patch(color=C_RED,   label="> 0 % missing"),
    ]
    fig.legend(handles=handles, loc="upper right", framealpha=0.9)
    plt.tight_layout()
    out = FIG_DIR / "fig1_missing_data.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 2 – Bet type distribution
# ──────────────────────────────────────────────────────────────────────────────

def fig2_bet_types() -> Path:
    """
    Montre la répartition des types de paris. Argument: on ne conserve que
    les marchés binaires standard (Yes/No et Up/Down) qui représentent
    la très grande majorité du volume.
    """
    df_token = _load_parquet("token_outcome")
    df_bars  = _load_parquet("trade_price_1m")

    # Per-market volume
    vol_pm = (
        df_bars.groupby("condition_id", observed=True)["notional_usdc_1m"]
        .sum().reset_index().rename(columns={"notional_usdc_1m": "vol_usdc"})
    )

    # Per-market outcome set
    label_sets = (
        df_token.assign(ll=df_token["outcome_label"].str.lower().str.strip())
        .groupby("condition_id", observed=True)["ll"]
        .apply(frozenset)
        .reset_index(name="label_set")
    )

    def classify(s: frozenset) -> str:
        if s == frozenset({"yes", "no"}):    return "Yes / No"
        if s == frozenset({"up", "down"}):   return "Up / Down"
        return "Exotic"

    label_sets["bet_type"] = label_sets["label_set"].apply(classify)
    merged = label_sets.merge(vol_pm, on="condition_id", how="left").fillna({"vol_usdc": 0})

    # Summary
    summary = merged.groupby("bet_type").agg(
        n_markets=("condition_id", "count"),
        vol_usdc= ("vol_usdc",    "sum"),
    ).reindex(["Yes / No", "Up / Down", "Exotic"]).fillna(0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Distribution of bet types — Polymarket 2025 markets",
                 fontsize=13, fontweight="bold")

    order  = summary.index.tolist()
    colors = [C_BLUE, C_GREEN, C_GRAY]

    # Left: number of markets
    bars1 = ax1.bar(order, summary["n_markets"], color=colors,
                    edgecolor="white", linewidth=0.8)
    ax1.set_title("Number of markets by type")
    ax1.set_ylabel("Number of markets")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 100,
                 f"{int(h):,}", ha="center", va="bottom", fontsize=10)

    # Right: volume pie
    vol_vals = summary["vol_usdc"].values
    explode  = [0.04 if c != C_GRAY else 0.0 for c in colors]
    wedges, texts, autotexts = ax2.pie(
        vol_vals, labels=order, autopct="%1.1f%%",
        colors=colors, explode=explode,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops=dict(fontsize=11),
    )
    for at in autotexts:
        at.set_fontsize(10.5)
        at.set_fontweight("bold")
    ax2.set_title("Share of total USDC volume")

    # Annotation
    n_std  = int(summary.loc[["Yes / No", "Up / Down"], "n_markets"].sum())
    n_tot  = int(summary["n_markets"].sum())
    v_std  = summary.loc[["Yes / No", "Up / Down"], "vol_usdc"].sum()
    v_tot  = summary["vol_usdc"].sum()
    fig.text(0.5, -0.04,
             f"Standard markets (Yes/No + Up/Down) : {n_std:,} markets "
             f"({n_std/n_tot*100:.1f}% of total) "
             f"and {v_std/v_tot*100:.1f}% of total volume.",
             ha="center", fontsize=10.5, style="italic", color=C_GRAY)

    plt.tight_layout()
    out = FIG_DIR / "fig2_bet_types.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 3 – Volume vs Spread scatter (liquidity filter justification)
# ──────────────────────────────────────────────────────────────────────────────

def fig3_volume_spread() -> Path:
    """
    Graphique de Distribution Cumulative Complémentaire (CCDF) du Volume USDC.
    - Option A : Montre le % de marchés conservés en fonction du seuil de volume.
    """
    df_bars = _load_parquet("trade_price_1m")

    pm = (
        df_bars.groupby("condition_id", observed=True)
        .agg(vol_usdc = ("notional_usdc_1m", "sum"))
        .reset_index()
    )
    pm = pm[pm["vol_usdc"] > 0]

    THRESHOLD = 1_000

    # ── CDF Calculation ────────────────────────────────────────────────────────
    vols = np.sort(pm["vol_usdc"].values)
    n = len(vols)
    # CCDF: proportion of markets with volume >= x
    ccdf = np.arange(n, 0, -1) / n * 100.0

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(vols, ccdf, color=C_BLUE, linewidth=3, zorder=5, label="Complementary cumulative distribution")

    # Threshold line
    ax.axvline(THRESHOLD, color=C_RED, linewidth=2.2, linestyle="--",
               label=f"Selected threshold = ${THRESHOLD:,}")

    # Point at threshold
    pct_above = (pm["vol_usdc"] >= THRESHOLD).mean() * 100
    ax.scatter([THRESHOLD], [pct_above], color=C_RED, s=60, zorder=6)

    # Annotation
    ax.annotate(
        f"{pct_above:.1f}% of markets\nhave a volume \u2265 {THRESHOLD:,} USDC",
        xy=(THRESHOLD, pct_above),
        xytext=(THRESHOLD * 5, pct_above + 15),
        arrowprops=dict(arrowstyle="->", color="#111", lw=1.4),
        fontsize=10, bbox=dict(boxstyle="round,pad=0.35", fc="lightyellow", ec="#aaa"),
    )

    ax.set_xscale("log")
    ax.set_xlabel("USDC Volume Threshold (log scale)")
    ax.set_ylabel("Percentage of retained markets (%)")
    ax.set_title("Cumulative Distribution of USDC Volume (Option A)\n"
                 "Justification of liquidity threshold impact")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_ylim(0, 105)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(framealpha=0.92, fontsize=9.5, loc="upper right")

    plt.tight_layout()
    out = FIG_DIR / "fig3_volume_spread.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 4 – Trades vs Δt (activity filter justification)
# ──────────────────────────────────────────────────────────────────────────────

def fig4_trades_dt() -> Path:
    """
    Log-log scatter Nb trades vs Δt moyen entre barres actives.
    - Bins log-espacés sur toute la plage de trades
    - Courbe médiane lisse + bande Q12.5–Q87.5 (±75% central)
    - Seuil 1 000 trades / 30 min justifié visuellement
    """
    df_bars = _load_parquet("trade_price_1m")

    active = df_bars[df_bars["trades_count_1m"] > 0].copy()
    active = active.sort_values(["condition_id", "minute_ts"])
    active["prev_ts"]     = active.groupby("condition_id", observed=True)["minute_ts"].shift(1)
    active["delta_t_min"] = (active["minute_ts"] - active["prev_ts"]).dt.total_seconds() / 60.0

    pm = (
        active.dropna(subset=["delta_t_min"])
        .groupby("condition_id", observed=True)
        .agg(
            total_trades = ("trades_count_1m", "sum"),
            mean_dt      = ("delta_t_min",     "mean"),
        )
        .reset_index()
    )
    pm = pm[(pm["total_trades"] > 0) & (pm["mean_dt"] > 0)]

    THRESHOLD_TRADES = 300
    THRESHOLD_DT_MIN = 10.0

    # ── Log-spaced bins covering full trades range ─────────────────────────────
    t_min = pm["total_trades"].min()
    t_max = pm["total_trades"].max()
    bin_edges = np.logspace(np.log10(max(t_min, 1)), np.log10(t_max), 55)

    mids, medians, q125, q875 = [], [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        chunk = pm[(pm["total_trades"] >= lo) & (pm["total_trades"] < hi)]["mean_dt"]
        if len(chunk) >= 4:
            mids.append(np.sqrt(lo * hi))
            medians.append(np.median(chunk))
            q125.append(np.percentile(chunk, 12.5))
            q875.append(np.percentile(chunk, 87.5))

    mids    = np.array(mids)
    medians = np.array(medians)
    q125    = np.array(q125)
    q875    = np.array(q875)

    # ── Plot ───────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))

    below = pm[pm["total_trades"] <  THRESHOLD_TRADES]
    above = pm[pm["total_trades"] >= THRESHOLD_TRADES]

    ax.scatter(below["total_trades"], below["mean_dt"],
               s=5, alpha=0.22, color=C_RED,  label=f"< {THRESHOLD_TRADES:,} trades (rejected)",   rasterized=True)
    ax.scatter(above["total_trades"], above["mean_dt"],
               s=5, alpha=0.18, color=C_BLUE, label=f">= {THRESHOLD_TRADES:,} trades (retained)", rasterized=True)

    # Threshold lines
    ax.axvline(THRESHOLD_TRADES, color=C_RED,    linewidth=2.2, linestyle="--",
               label=f"Activity threshold = {THRESHOLD_TRADES:,} trades")
    ax.axhline(THRESHOLD_DT_MIN, color=C_ORANGE, linewidth=2.0, linestyle=":",
               label=f"\u0394t threshold = {THRESHOLD_DT_MIN:.0f} min")

    # Band ±75% (Q12.5–Q87.5)
    ax.fill_between(mids, q125, q875,
                    alpha=0.18, color=C_GREEN, zorder=3,
                    label="Q12.5–Q87.5 Band (central 75%)")

    # Smooth median curve
    ax.plot(mids, medians, color=C_GREEN, linewidth=3, zorder=6,
            label="Median \u0394t (log-spaced bins)", solid_capstyle="round")

    # Exploitable zone annotation
    ax.text(
        THRESHOLD_TRADES * 2.0, THRESHOLD_DT_MIN * 0.45,
        f"Exploitable zone\n(trades \u2265 {THRESHOLD_TRADES} & \u0394t < {THRESHOLD_DT_MIN:.0f} min)",
        fontsize=9.5, color=C_GREEN, va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="honeydew", ec=C_GREEN, lw=1),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total number of transactions per market (log scale)")
    ax.set_ylabel("Mean \u0394t between active bars (minutes, log scale)")
    ax.set_title(
        f"Activity vs Update Frequency \u2014 thresholds = {THRESHOLD_TRADES} trades / {THRESHOLD_DT_MIN:.0f} min\n"
        "(band = Q12.5\u2013Q87.5, curve = median per log bin)"
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f} min"))
    ax.legend(framealpha=0.92, fontsize=9.5, loc="upper right")

    plt.tight_layout()
    out = FIG_DIR / "fig4_trades_dt.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 5 – Semantic filter (stacked bar: retained vs rejected)
# ──────────────────────────────────────────────────────────────────────────────

def fig5_semantic() -> Path:
    """
    Horizontal bar chart: distribution des catégories LLM sur tous les marchés.
    """
    try:
        df_cat = _load_parquet("market_categories")
    except Exception:
        print("  ⚠  market_categories.parquet introuvable – skip fig5")
        return FIG_DIR / "fig5_semantic.pdf"

    counts = df_cat["llm_category"].value_counts().sort_values(ascending=True)
    # Keep top 20 categories
    counts = counts.tail(20)
    total = counts.sum()

    # Color: Crypto Prices gets a special highlight, others use palette
    palette = [
        "#93C5FD" if cat != "Crypto Prices" else C_BLUE
        for cat in counts.index
    ]

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(counts.index, counts.values, color=palette,
                   edgecolor="white", linewidth=0.6)

    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(bar.get_width() + total * 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,}  ({pct:.1f}%)",
                va="center", ha="left", fontsize=9)

    ax.set_xlabel("Number of markets")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlim(0, counts.max() * 1.22)
    ax.set_title("LLM-assigned Category Distribution — All 58,182 Polymarket Markets",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()
    out = FIG_DIR / "fig5_semantic.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 6 – Funnel waterfall
# ──────────────────────────────────────────────────────────────────────────────

def fig6_funnel_waterfall() -> Path:
    """
    Diagramme en cascade (waterfall) montrant l'attrition à chaque filtre.
    """
    data = _load_json("funnel_attrition.json")
    steps = data.get("attrition", [])
    if not steps:
        print("  ⚠  funnel_attrition.json vide – skip fig6")
        return FIG_DIR / "fig6_funnel_waterfall.pdf"

    labels  = ["Raw"] + [f"[{s['step']}] {s['label']}" for s in steps]
    n_vals  = [steps[0]["n_before"]] + [s["n_after"] for s in steps]

    n_total = n_vals[0]

    fig, ax = plt.subplots(figsize=(14, 6))

    y_pos = list(range(len(labels)))
    bar_colors = [C_BLUE] + [
        C_GREEN if i == len(steps) - 1 else C_ORANGE
        for i in range(len(steps))
    ]

    bars = ax.barh(y_pos, n_vals, color=bar_colors, edgecolor="white",
                   linewidth=0.8, height=0.65)

    # Value labels
    for bar, val, lab in zip(bars, n_vals, labels):
        pct = val / n_total * 100
        ax.text(bar.get_width() + n_total * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:,}  ({pct:.1f}%)",
                va="center", ha="left", fontsize=9.5, color="#1e293b")

    # Drop annotations between bars
    for i in range(1, len(n_vals)):
        dropped  = n_vals[i-1] - n_vals[i]
        if dropped > 0:
            ax.annotate(
                f"−{dropped:,}",
                xy=(n_vals[i], y_pos[i] + 0.5),
                xytext=(n_vals[i] - n_total * 0.03, y_pos[i] + 0.5),
                fontsize=8.5, color=C_RED, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=C_RED, lw=1),
            )

    # Clean axis
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Number of remaining markets")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlim(0, n_total * 1.22)
    ax.set_title("Selection Funnel — Attrition at each filter", fontsize=13, fontweight="bold")
    ax.axvline(n_vals[-1], color=C_GREEN, linewidth=1.5, linestyle=":",
               label=f"Final universe: {n_vals[-1]:,} markets")
    ax.legend(loc="lower right", fontsize=10)

    # Colour legend
    handles = [
        mpatches.Patch(color=C_BLUE,   label="Raw database"),
        mpatches.Patch(color=C_ORANGE, label="Intermediate filter"),
        mpatches.Patch(color=C_GREEN,  label="Final result"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out = FIG_DIR / "fig6_funnel_waterfall.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# FIG 7 – LLM Categories Retained vs Rejected
# ──────────────────────────────────────────────────────────────────────────────

def fig7_keywords() -> Path:
    """
    Bar chart: top LLM categories pour marchés conservés vs rejetés.
    """
    try:
        df_clusters = _load_parquet("semantic_clusters")
        df_market   = _load_parquet("market")
        df_cat      = _load_parquet("market_categories")
    except Exception:
        print("  ⚠  fichier introuvable – skip fig7")
        return FIG_DIR / "fig7_keywords.pdf"

    # Merge market, categories and clusters
    df_merged = df_market[["market_id", "condition_id"]].merge(
        df_cat[["market_id", "llm_category"]], on="market_id", how="inner"
    ).merge(
        df_clusters[["condition_id", "is_tradfi"]], on="condition_id", how="inner"
    )

    # Compute stats per category
    stats = df_merged.groupby("llm_category")["is_tradfi"].agg(
        total="count",
        kept="sum",
        rejected=lambda x: (x == False).sum()
    ).reset_index()

    stats["pct_kept"] = stats["kept"] / stats["total"] * 100
    stats["pct_rejected"] = stats["rejected"] / stats["total"] * 100

    # Filter out categories with less than 10 markets to avoid small outliers
    stats_filtered = stats[stats["total"] >= 10].copy()

    # Get top 10 categories by kept % and rejected %
    top_keep = stats_filtered.sort_values("pct_kept", ascending=False).head(10)
    top_rej  = stats_filtered.sort_values("pct_rejected", ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Top 10 LLM Categories by Retention and Rejection Rate",
                 fontsize=12, fontweight="bold")

    # Plot Kept
    ax = axes[0]
    y_labels = top_keep["llm_category"].values[::-1]
    pcts = top_keep["pct_kept"].values[::-1]
    bars = ax.barh(y_labels, pcts, color=C_BLUE, edgecolor="white", linewidth=0.5)
    ax.set_title("Top 10 Categories by Retention Rate\n(Percentage Kept)")
    ax.set_xlabel("Retention rate (%)")
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.grid(True, which="both", ls="--", alpha=0.25)
    ax.tick_params(axis="y", labelsize=9.5)

    # Plot Rejected
    ax = axes[1]
    y_labels = top_rej["llm_category"].values[::-1]
    pcts = top_rej["pct_rejected"].values[::-1]
    bars = ax.barh(y_labels, pcts, color=C_GRAY, edgecolor="white", linewidth=0.5)
    ax.set_title("Top 10 Categories by Rejection Rate\n(Percentage Rejected)")
    ax.set_xlabel("Rejection rate (%)")
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.grid(True, which="both", ls="--", alpha=0.25)
    ax.tick_params(axis="y", labelsize=9.5)

    plt.tight_layout()
    out = FIG_DIR / "fig7_keywords.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  ✓  {out.name}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def generate_all() -> list[Path]:
    print("Generating figures …")
    figs = []
    figs.append(fig1_missing_data())
    figs.append(fig2_bet_types())
    figs.append(fig3_volume_spread())
    figs.append(fig4_trades_dt())
    # Skip Figure 5 as requested by the user
    # figs.append(fig5_semantic())
    figs.append(fig6_funnel_waterfall())
    figs.append(fig7_keywords())
    print(f"\nAll {len(figs)} figures saved to {FIG_DIR}/")
    return figs


if __name__ == "__main__":
    generate_all()
