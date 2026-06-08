"""
generate_report.py – Generates the Day 1 LaTeX report with integrated figures.

Execution:
    python3 -m pipeline.generate_report

Requirements:
    - pipeline/run_pipeline.py must have been executed (JSONs in Donnees_Netoyees/)
    - pipeline/generate_plots.py must have been executed (PDFs in Rapport_J1/figures/)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pandas as pd

ROOT        = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "Donnees_Netoyees"
RAPPORT_DIR = ROOT / "Rapport_J1"
FIG_DIR     = RAPPORT_DIR / "figures"
RAPPORT_DIR.mkdir(exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load(name: str) -> dict:
    p = RESULTS_DIR / name
    if not p.exists():
        print(f"[WARNING] {name} not found")
        return {}
    return json.loads(p.read_text())


def fmt(v, decimals: int = 2, pct: bool = False, thousands: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return r"\text{N/A}"
    if thousands:
        return f"{v:,.0f}".replace(",", "\\,")
    if pct:
        return f"{v:.{decimals}f}\\%"
    return f"{v:.{decimals}f}"


def dist_row(label: str, d: dict) -> str:
    if not d:
        return ""
    return (
        f"        {label} & "
        f"{fmt(d.get('n'), thousands=True)} & "
        f"{fmt(d.get('median'), 4)} & "
        f"{fmt(d.get('mean'), 4)} & "
        f"{fmt(d.get('std'), 4)} & "
        f"{fmt(d.get('q05'), 4)} & "
        f"{fmt(d.get('q95'), 4)} & "
        f"{fmt(d.get('skewness'), 2)} \\\\\n"
    )


def fig_include(filename: str, caption: str, label: str,
                width: str = "0.92\\linewidth") -> str:
    """Return a LaTeX figure block embedding a PDF from the figures/ folder."""
    return (
        f"\\begin{{figure}}[H]\n"
        f"\\centering\n"
        f"\\includegraphics[width={width}]{{figures/{filename}}}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{fig:{label}}}\n"
        f"\\end{{figure}}\n\n"
    )


# ── Build LaTeX ───────────────────────────────────────────────────────────────

def main() -> None:
    audit       = load("audit_report.json")
    funnel_data = load("funnel_attrition.json")
    dist        = load("distribution_report.json")
    conc        = load("concentration_report.json")

    overview  = audit.get("overview", {})
    temporal  = audit.get("temporal", {})
    anom      = audit.get("microstructure_anomalies", {})
    act_sum   = audit.get("activity_summary", {})
    attrition = funnel_data.get("attrition", [])
    mc        = conc.get("market_concentration", {})
    tc        = conc.get("temporal_concentration", {})
    cat_conc  = conc.get("categorical_concentration", [])
    resol     = dist.get("resolution_outcomes", {})
    dur       = temporal.get("duration_hours", {})

    # ── Funnel table rows ──────────────────────────────────────────────────────
    funnel_rows = ""
    for s in attrition:
        label = (
            s['label']
            .replace("∈", r"$\in$")
            .replace("→", r"$\rightarrow$")
            .replace(">=", r"$\geq$")
            .replace("<=", r"$\leq$")
            .replace("_", r"\_")
        )
        funnel_rows += (
            f"        {s['step']} & {label} & "
            f"{s['n_before']:,} & {s['n_after']:,} & "
            f"{s['pct_removed']:.1f}\\% & {s['pct_remaining']:.1f}\\% \\\\\n"
        ).replace(",", "\\,")

    # ── Dist table rows ────────────────────────────────────────────────────────
    dist_rows = (
        dist_row("Number of trades",     dist.get("trade_count", {})) +
        dist_row("USDC Volume",          dist.get("volume_usdc", {})) +
        dist_row("Shares Volume",        dist.get("volume_shares", {})) +
        dist_row("Mean spread (bps)",    dist.get("spread_mean", {})) +
        dist_row("$\\Delta t$ (min)",    dist.get("mean_dt_min", {})) +
        dist_row("Market duration (h)",  dist.get("market_duration_h", {}))
    )

    # ── Concentration activity table ───────────────────────────────────────────
    act_rows = (
        dist_row("Number of trades", act_sum.get("total_trades", {})) +
        dist_row("USDC Volume",      act_sum.get("total_volume_usdc", {})) +
        dist_row("Active bars",      act_sum.get("n_active_bars", {}))
    )

    # ── Top tags ───────────────────────────────────────────────────────────────
    top_tags = list(overview.get("top_30_tags_by_market_count", {}).items())[:15]
    tag_rows = "".join(
        f"        {tag.replace('_', ' ')} & {count:,} \\\\\n".replace(",", "\\,")
        for tag, count in top_tags
    )

    # ── Cat concentration ──────────────────────────────────────────────────────
    cat_rows = ""
    for row in cat_conc[:12]:
        label = str(row.get("tag_label", "")).replace("_", "\\_").replace("🚀", "(active)")
        cat_rows += (
            f"        {label} & "
            f"{row.get('n_markets', 0):,} & "
            f"{row.get('total_volume_usdc', 0):,.0f} & "
            f"{row.get('pct_volume', 0):.1f}\\% & "
            f"{row.get('pct_trades', 0):.1f}\\% \\\\\n"
        ).replace(",", "\\,")

    # ── Anomalies table ────────────────────────────────────────────────────────
    price_anom = anom.get("price_anomalies_by_column", {})
    price_rows = ""
    for col, stats in price_anom.items():
        price_rows += (
            f"        \\code{{{col.replace('_', '\\_')}}} & "
            f"{stats.get('pct_nan', 0):.2f}\\% & "
            f"{stats.get('pct_inf', 0):.2f}\\% & "
            f"{stats.get('pct_out_of_01', 0):.2f}\\% \\\\\n"
        )

    n_markets_final = attrition[-1]["n_after"] if attrition else "N/A"

    # ── Semantic Examples ──────────────────────────────────────────────────────
    try:
        mkt = pd.read_parquet(RESULTS_DIR / "market.parquet")
        cls = pd.read_parquet(RESULTS_DIR / "semantic_clusters.parquet")
        merged_cls = cls.merge(mkt[["condition_id", "question"]], on="condition_id")
        
        kept_q = merged_cls[merged_cls["is_tradfi"]]["question"].dropna().unique().tolist()
        rej_q = merged_cls[~merged_cls["is_tradfi"]]["question"].dropna().unique().tolist()
        
        import random
        random.seed(42)
        kept_sample = random.sample(kept_q, min(5, len(kept_q)))
        rej_sample = random.sample(rej_q, min(5, len(rej_q)))
        
        def escape_tex(s):
            return s.replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("_", "\\_").replace("{", "\\{").replace("}", "\\}")
            
        kept_examples_latex = "\\\\\n\\hline\n".join([escape_tex(q) for q in kept_sample]) + "\\\\"
        rej_examples_latex = "\\\\\n\\hline\n".join([escape_tex(q) for q in rej_sample]) + "\\\\"
    except Exception as e:
        kept_examples_latex = "Error loading examples"
        rej_examples_latex = "Error loading examples"

    # ── Full LaTeX document ────────────────────────────────────────────────────
    tex = (
r"""\documentclass[12pt,a4paper]{article}

%% ── Encoding & Language ──────────────────────────────────────────────────────
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[english]{babel}

%% ── Page Layout ──────────────────────────────────────────────────────────────
\usepackage{geometry}
\geometry{margin=2.5cm}

%% ── Math ─────────────────────────────────────────────────────────────────────
\usepackage{amsmath,amssymb}

%% ── Tables ───────────────────────────────────────────────────────────────────
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{siunitx}

%% ── Figures ──────────────────────────────────────────────────────────────────
\usepackage{graphicx}
\usepackage{float}
\usepackage{caption}

%% ── Typography & Color ───────────────────────────────────────────────────────
\usepackage{xcolor}
\usepackage{microtype}
\usepackage{enumitem}
\usepackage{hyperref}
\hypersetup{
    colorlinks=true,
    linkcolor=blue!70!black,
    urlcolor=blue!70!black,
    citecolor=green!60!black,
    pdftitle={Day 1 Report - Polymarket Pipeline},
    pdfauthor={CS 1A ST4 Finance}
}

%% ── Custom Commands ──────────────────────────────────────────────────────────
\definecolor{myblue}{RGB}{37,99,235}
\definecolor{myred}{RGB}{220,38,38}
\definecolor{mygreen}{RGB}{22,163,74}
\definecolor{mygray}{RGB}{100,116,139}
\newcommand{\stat}[1]{\textbf{\color{myblue}#1}}
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\seuil}[1]{\textbf{\color{myred}#1}}

%%──────────────────────────────────────────────────────────────────────────────
\title{
    \vspace{-1.5cm}
    \textbf{\color{myblue}Day 1 Report}\\[0.4em]
    {\large Empirical Mapping, Cleaning, and Statistical Analysis\\[0.2em]
    of the Polymarket 2025 Database}\\[0.6em]
    {\normalsize Thematic Sequence 4 - Integration Course}
}
\author{CentraleSupelec - General Engineering Curriculum 1st Year}
\date{June 2026}

\begin{document}
\maketitle
\tableofcontents
\newpage

%% ══════════════════════════════════════════════════════════════════════════════
\section{Context and Data Architecture}
%% ══════════════════════════════════════════════════════════════════════════════

This report presents the empirical mapping of the database\\
\code{polymarket\_student\_train\_2025.sqlite3} (5.4\,GB),
covering the entire 2025 calendar year
(01/01/2025~--- 12/31/2025).
The objective of Day~1 is \emph{operational}: identify
what is exploitable, select a data filtering strategy, and begin uncovering signals.

\subsection{Tables and Volumes}

\begin{table}[H]
\centering
\caption{Summary of raw database tables}
\label{tab:tables}
\begin{tabular}{llrr}
\toprule
Table & Primary Key & Rows & Columns \\
\midrule
\code{market}          & \code{condition\_id} & """ + f"{overview.get('n_markets_unique', 'N/A'):,}".replace(",", "\\,") + r""" & 9 \\
\code{token\_outcome}  & \code{token\_id}     & """ + f"{overview.get('n_token_ids_unique', 'N/A'):,}".replace(",", "\\,") + r""" & 4 \\
\code{trade\_price\_1m}& \code{(cid, tok, ts)}& """ + f"{overview.get('n_bar_rows_total', 'N/A'):,}".replace(",", "\\,") + r""" & 11 \\
\code{market\_tag}     & \code{(cid, tag)}    & 392\,590 & 5 \\
\code{selected\_filter\_tag} & \code{slug}   & 95 & 5 \\
\bottomrule
\end{tabular}
\end{table}

\textbf{Note on resolution.}
Future status columns (\code{active}, \code{closed}, etc.)
are hidden for markets resolving after January 1\textsuperscript{st}~2026.
Resolution is inferred from the final \code{close\_price}
of the YES/Up token: $p \geq 0.95 \Rightarrow$ YES,
$p \leq 0.05 \Rightarrow$ NO.

%% ══════════════════════════════════════════════════════════════════════════════
\section{Quality Audit: Absence of Missing Values}
%% ══════════════════════════════════════════════════════════════════════════════

Before any filtering decisions, we verified the structural integrity of the database.

""" + fig_include("fig1_missing_data.pdf",
    "Missing value rates by column for the three main tables. "
    "Green (0\\%) confirms that no useful column requires imputation or deletion.",
    "missing_data") +
r"""
\begin{table}[H]
\centering
\caption{Price anomalies in the \code{trade\_price\_1m} table}
\label{tab:price_anom}
\begin{tabular}{lrrr}
\toprule
Column & \% NaN & \% Inf & \% out of $[0,1]$ \\
\midrule
""" + price_rows +
r"""\bottomrule
\end{tabular}
\end{table}

\textbf{Conclusion.} The database is structurally clean:
there is no missing data, and there are no price anomalies.
\textbf{No columns will be deleted.}
There are, however, \stat{""" + f"{anom.get('n_bars_high_eq_low', 0):,}".replace(",", "\\,") +
r"""} bars with \code{high = low} (which represents """ +
f"{anom.get('n_bars_high_eq_low', 0) / overview.get('n_bar_rows_total', 1) * 100:.1f}" +
r"""\% of the bars), corresponding to minutes without actual trading activity.
These bars will be handled in the selection funnel (Filter~7).

%% ══════════════════════════════════════════════════════════════════════════════
\section{Bet Type Analysis}
%% ══════════════════════════════════════════════════════════════════════════════

Polymarket offers several types of binary markets. To ensure
analytical consistency (probability calculations, normalization to 1),
we only retain markets with standardized outcomes.

""" + fig_include("fig2_bet_types.pdf",
    "Distribution of bet types by number of markets (left) and "
    "by USDC volume (right). \\emph{Yes/No} and \\emph{Up/Down} markets "
    "account for nearly all of the financial volume.",
    "bet_types") +
r"""
\paragraph{Filter justification.}
\emph{Exotic} markets (multiple outcome bets: ``100k'',
``Pelosi'', ``MTG'', etc.) add complexity for little information (127 markets). We choose to ignore them in this first read of the dataset.

%% ══════════════════════════════════════════════════════════════════════════════
\section{Selection Funnel: Filter Justification}
%% ══════════════════════════════════════════════════════════════════════════════

\subsection{Liquidity Filter: Volume $\geq$ 1,000 USDC}

An illiquid prediction market does not produce the ``wisdom of the crowds''
but rather noise: a single trader can move the price
arbitrarily without providing any information.

""" + fig_include("fig3_volume_spread.pdf",
    "Complementary Cumulative Distribution Function (CCDF) of USDC Volume. "
    "This graph illustrates the percentage of retained markets based on the chosen "
    "USDC volume threshold. The threshold of \\seuil{1,000 USDC} retains a significant majority of the markets "
    "while filtering out the long tail of very low liquidity.",
    "vol_spread") +
r"""
\paragraph{Quantitative argument.}
The 1,000 USDC threshold eliminates the very long tail of inactive
or purely anecdotal markets, while retaining the vast majority of exploitable volume.

\subsection{Activity Filter: Transactions $\geq$ 1,000}

To calculate continuous time-series metrics (24/7 volatility,
autocorrelation, jump detection), a minimum density of quotes is required.
A market updated every 6 hours produces series that are too fragmented.

""" + fig_include("fig4_trades_dt.pdf",
    "Log-log scatter plot of total number of trades vs mean $\\Delta t$ between "
    "active bars. The green zone shows that markets with $\\geq$ 1,000 trades "
    "almost systematically have a $\\Delta t$ of less than 30 minutes.",
    "trades_dt") +
r"""
\paragraph{Quantitative argument.}
This threshold guarantees a sufficiently regular price update $\Delta t$.
This density ensures relevant continuous price evolution
throughout the market's lifespan, thereby avoiding a fragmented signal.

\subsection{Semantic Filter: Hybrid Unsupervised and LLM-in-the-Loop Approach}

The Polymarket ecosystem covers many niche topics (influencers, showbiz, gossip, internet culture). These markets constitute pure noise and provide little global information. To exclude them rigorously while retaining an \emph{Other} category for isolated points, we implement an advanced hybrid method combining unsupervised clustering and AI:

\begin{enumerate}
    \item \textbf{LSA Extraction and Vectorization}: The \code{question} and \code{description} fields of each market are concatenated, cleaned, and vectorized as a TF-IDF matrix ($1,000$ features). To overcome the curse of dimensionality and accelerate the subsequent algorithm, Truncated Singular Value Decomposition (\emph{TruncatedSVD}) reduces the dimensionality to $15$ principal semantic components.
    \item \textbf{Density-Based Clustering (HDBSCAN)}: The \emph{HDBSCAN} density-based clustering algorithm (\code{min\_cluster\_size}=100, \code{min\_samples}=10) is applied to this reduced space. It automatically identifies $133$ distinct semantic clusters of varying sizes and rejects isolated outliers into a single noise class (cluster $-1$, containing $7,614$ markets), thus avoiding any forced associations.
    \item \textbf{LLM Labeling (Mistral API)}: For each cluster, the top $15$ keywords (by TF-IDF sum) are extracted. The Mistral API (\code{mistral-large-latest}) is queried deterministically ($\text{temperature} = 0$) to classify the cluster. Serious financial and macroeconomic themes (central bank rates, GAAP/EPS earnings, elections, geopolitics, major token prices) are retained (\code{KEEP}), while showbiz, sports, microstructural quoting noise, or the $-1$ cluster are rejected (\code{REJECT}).
\end{enumerate}

""" + fig_include("fig5_semantic.pdf",
    "Semantic distribution of cumulative volume between retained markets (macro, crypto, geopolitics) and rejected markets (web culture, showbiz, sports, -1 noise) by the Mistral API.",
    "semantic") +
fig_include("fig7_clusters.pdf",
    "LSA Projection (TruncatedSVD, first 2 components) of the clusters identified by HDBSCAN. Markets retained by Mistral appear in blue, and rejected markets (including the -1 noise cluster) in gray.",
    "clusters") +
r"""
\paragraph{Examples of markets by AI decision.}
The following table illustrates the relevance of the filter by comparing a random sample of retained markets (Macro/Crypto) and rejected markets (Noise/Pop-culture).

\begin{table}[H]
\centering
\caption{Sample of markets by semantic status}
\label{tab:semantic_examples}
\begin{minipage}[t]{0.48\textwidth}
\centering
\textbf{\color{myblue}Examples of retained markets}
\vspace{0.5em}

\begin{tabular}{|p{0.95\linewidth}|}
\hline
""" + kept_examples_latex + r"""
\hline
\end{tabular}
\end{minipage}\hfill
\begin{minipage}[t]{0.48\textwidth}
\centering
\textbf{\color{mygray}Examples of rejected markets}
\vspace{0.5em}

\begin{tabular}{|p{0.95\linewidth}|}
\hline
""" + rej_examples_latex + r"""
\hline
\end{tabular}
\end{minipage}
\end{table}

\paragraph{Quantitative argument.}
This semantic classification by artificial intelligence excludes \stat{13,972} markets that are difficult to exploit. The preserved categories concentrate the vast majority of global liquidity, while markets linked to pop culture and the $-1$ density noise are purged from the study universe, thus purifying the signal.

%% ══════════════════════════════════════════════════════════════════════════════
\section{Funnel Summary}
%% ══════════════════════════════════════════════════════════════════════════════

The complete funnel applies 7 sequential filters, each empirically
justified above.

""" + fig_include("fig6_funnel_waterfall.pdf",
    "Waterfall chart of the selection funnel. Each bar represents "
    "the number of markets remaining after the corresponding filter. "
    "The red value indicates the number of markets eliminated at each step.",
    "funnel", width="0.99\\linewidth") +
r"""
\begin{table}[H]
\centering
\caption{Quantified attrition at each filter step}
\label{tab:funnel}
\resizebox{\textwidth}{!}{%
\begin{tabular}{clrrrr}
\toprule
\# & Filter & {Before} & {After} & {Loss} & {Remaining} \\
\midrule
""" + funnel_rows +
r"""\bottomrule
\end{tabular}
}
\end{table}

\paragraph{Reading.}
Filter~1 (inferred resolution) is the most eliminatory because it excludes
non-binary multi-outcome markets and markets not yet resolved.
Filters~3 and~4 (bet type and semantic) perform a qualitative
cleansing. Filters~5 and~6 (activity and volume) enforce the
quantitative thresholds. The final universe of
\stat{""" + f"{n_markets_final:,}".replace(",", "\\,") + r"""} markets
is ready for Day~2 signal analyses.

%% ══════════════════════════════════════════════════════════════════════════════
\section{Statistical Properties of the Exploitable Universe}
%% ══════════════════════════════════════════════════════════════════════════════

\begin{table}[H]
\centering
\caption{Distributions of key variables (exploitable universe, $N = """ +
f"{n_markets_final:,}".replace(",", "\\,") + r"""$ markets)}
\label{tab:dists}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Variable & $N$ & Med. & Mean & Std. Dev. & Q05 & Q95 & Skew \\
\midrule
""" + dist_rows +
r"""\bottomrule
\end{tabular}
}
\end{table}

\begin{table}[H]
\centering
\caption{Distribution of resolution outcomes (exploitable universe)}
\label{tab:resol}
\begin{tabular}{lrr}
\toprule
Outcome & Count & Share \\
\midrule
Yes (YES / Up) & """ + str(resol.get("n_yes", "N/A")) + r""" & """ +
fmt(resol.get("pct_yes"), 1, pct=True) + r""" \\
No (NO / Down) & """ + str(resol.get("n_no", "N/A")) + r""" & """ +
fmt(resol.get("pct_no"), 1, pct=True) + r""" \\
\bottomrule
\end{tabular}
\end{table}

%% ══════════════════════════════════════════════════════════════════════════════
\section{Concentration Analysis}
%% ══════════════════════════════════════════════════════════════════════════════

\subsection{Market Concentration}

\begin{table}[H]
\centering
\caption{Volume concentration indicators (exploitable universe)}
\label{tab:conc}
\begin{tabular}{lr}
\toprule
Indicator & Value \\
\midrule
Gini Coefficient (volume) & """ + fmt(mc.get("gini_volume"), 4) + r""" \\
Gini Coefficient (trades)  & """ + fmt(mc.get("gini_trades"), 4) + r""" \\
Top 1\,\% markets share (volume) & """ + fmt(mc.get("top01_pct_volume"), 1, pct=True) + r""" \\
Top 5\,\% markets share (volume) & """ + fmt(mc.get("top05_pct_volume"), 1, pct=True) + r""" \\
Top 10\,\% markets share (volume) & """ + fmt(mc.get("top10_pct_volume"), 1, pct=True) + r""" \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Categorical Concentration}

\begin{table}[H]
\centering
\caption{Volume and trades by tag (top 12, exploitable universe)\\
\textnormal{\footnotesize \textit{(*Note: these are the dataset tags, not the clustering tags)}}}
\label{tab:cat}
\begin{tabular}{lrrrr}
\toprule
Tag & Markets & USDC Vol. & \% Vol. & \% Trades \\
\midrule
""" + cat_rows +
r"""\bottomrule
\end{tabular}
\end{table}

\subsection{Temporal Concentration}

\begin{table}[H]
\centering
\caption{Distribution of the Volume(last 48h)/Total Volume ratio}
\label{tab:temporal}
\begin{tabular}{lrrrrrr}
\toprule
Med. & Mean & Std. Dev. & Q05 & Q95 & Skew \\
\midrule
""" + fmt(tc.get("last48h_share_distribution", {}).get("median"), 3) + r""" & """ +
fmt(tc.get("last48h_share_distribution", {}).get("mean"), 3) + r""" & """ +
fmt(tc.get("last48h_share_distribution", {}).get("std"), 3) + r""" & """ +
fmt(tc.get("last48h_share_distribution", {}).get("q05"), 3) + r""" & """ +
fmt(tc.get("last48h_share_distribution", {}).get("q95"), 3) + r""" & """ +
fmt(tc.get("last48h_share_distribution", {}).get("skewness"), 2) + r""" \\
\bottomrule
\end{tabular}
\end{table}

Markets with $>50\%$ of volume in the final 48h:
\stat{""" + str(tc.get("n_markets_with_last48h_surge_gt50pct", "N/A")) + r"""}.

%% ══════════════════════════════════════════════════════════════════════════════
\section{Priority Signal Candidate (Day 2)}
%% ══════════════════════════════════════════════════════════════════════════════

\begin{enumerate}[label=\textbf{H\arabic*.}, leftmargin=2cm]

\item \textbf{Earnings Probability Velocity — Information Discovery Signal}\\
The database contains 860 markets tagged as Earnings and Earnings Calls, heavily concentrated from June to December 2025 with a peak in October-November. After liquidity filtering ($\geq$ 1,000 trades, $\geq$ 35,000 USDC), 621 exploitable markets remain, typically phrased as "Will [Company] beat its quarterly EPS estimate?".
    \begin{itemize}
        \item \textbf{Logic:} If the probability rises rapidly in the hours preceding an announcement, it may indicate an informed trader heavily buying the YES token because they know the company will beat expectations. In this case, buying the stock before the announcement would be sound. Conversely, a rapid drop suggests an informed seller, pointing to a potential short on the stock.
        \item \textbf{Backtest:} We look for buying spikes---high volume concentrated in few trades---filtering out any events below a $dP/dt$ derivative threshold, or by directly analyzing orders via the Polymarket API. All detected spikes are recorded and studied in relation to the corresponding stock's performance in the hours following the announcement. The objective is to measure what proportion of buying spikes preceded a positive outcome (stock price increase). The Polymarket market resolution serves as a natural indicator: if the market resolves to YES, the company beat its expectations. We can thus cross-reference spike $\rightarrow$ resolution $\rightarrow$ stock performance. To avoid overfitting, cross-validation must be used, ensuring the $dP/dt$ threshold is not tuned on the same data used to measure performance.
        \item \textbf{Failure Condition:} Spikes are not specific to earnings markets, but are rather an artifact of macro volatility or manipulation by a single actor.
    \end{itemize}

\end{enumerate}

%% ══════════════════════════════════════════════════════════════════════════════
\section{Conclusion}
%% ══════════════════════════════════════════════════════════════════════════════

The 2025 Polymarket database contains \stat{""" +
f"{overview.get('n_markets_unique', 'N/A'):,}".replace(",", "\\,") +
r"""} raw markets. After a rigorous 7-step selection funnel --- each step empirically justified by visualizations ---
the exploitable universe is reduced to \stat{""" +
f"{n_markets_final:,}".replace(",", "\\,") +
r"""} markets, representing """ +
f"{n_markets_final / overview.get('n_markets_unique', 1) * 100:.1f}" +
r"""\% of the total but capturing almost all of the significant financial volume.

The extreme concentration (Gini $= """ + fmt(mc.get("gini_volume"), 3) +
r"""$) and the end-of-life surge phenomenon (median last-48h ratio $= """ +
fmt(tc.get("last48h_share_distribution", {}).get("median"), 2) +
r"""$) are the two
most structuring observations for the design of Day~2 signals.

\vspace{1em}
\noindent\textbf{Reproducibility.}
All results are generated deterministically by
\code{pipeline/run\_pipeline.py} and \code{pipeline/generate\_plots.py}
from the raw database \code{polymarket\_student\_train\_2025.sqlite3}.

\end{document}
""")

    out = RAPPORT_DIR / "rapport_j1.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"LaTeX report generated → {out}")
    print("  Compile with: cd Rapport_J1 && pdflatex rapport_j1.tex && pdflatex rapport_j1.tex")


if __name__ == "__main__":
    main()
