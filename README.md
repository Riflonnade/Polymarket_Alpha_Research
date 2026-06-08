# Polymarket to S&P 100 Causal Trading Pipeline

This repository contains the complete quantitative research and execution pipeline for **Strategy 1 (S1)**, designed to identify and exploit lead-lag relationships between thematic prediction markets (Polymarket) and public equity markets (S&P 100).

The strategy utilizes a directed bipartite causal graph where source nodes represent aggregate Polymarket thematic categories, destination nodes represent individual stocks, and edges represent Granger-causal links. Portfolio weights are optimized dynamically under realistic constraints, market liquidity depth, and execution latency.

For the full theoretical foundation, data audit, and empirical analysis, please refer to the final report: [Rapport_Final_S1.pdf](./Rapport_Final_S1.pdf).

---

## 🗺️ Pipeline Architecture

```mermaid
graph TD
    raw["Raw SQLite Database<br>(58,182 Markets)"] --> funnel["7-Step Usability Funnel<br>(14,465 Markets)"]
    funnel --> features["Feature Engineering<br>(25 Market-Level Features)"]
    features --> aggregation["Polarity-Adjusted & Volume-Weighted<br>Category Consensus Signals"]
    aggregation --> causal["Causal Discovery<br>(Granger Causality & Tree-Based permutation)"]
    causal --> signals["Causal Signal Construction<br>(Regime-filtered & time-lagged)"]
    signals --> portfolio["Portfolio Optimization<br>(Constrained Dynamic Programming)"]
```

---



## 📂 Code Repository Structure

The code is organized into a modular pipeline:
- **`pipeline/config.py`**: Centralized configuration parameters (paths, thresholds).
- **`pipeline/db_loader.py`**: High-performance SQLite-to-Parquet cached data loader.
- **`pipeline/dynamic_classifier.py`**: Dynamic runtime LLM zero-shot categorization & polarity mapping.
- **`pipeline/step1_audit.py`**: Vectorized data quality audit and microstructure profiling.
- **`pipeline/step2_funnel.py`**: 7-stage sequential usability filter.
- **`pipeline/step3_distributions.py`**: Statistical distributions of trades, volumes, and durations.
- **`pipeline/step4_concentration.py`**: Volume, trades, categorical, and temporal Gini concentration analysis.
- **`pipeline/step5_llm_categories.py`**: Off-line LLM topic labeling.
- **`pipeline/step5_b_market_polarity.py`**: Off-line LLM sentiment polarity labeling.
- **`pipeline/step6_features.py`**: Rolling statistical feature extraction on a dense 1-minute grid.
- **`pipeline/step7_causal_graph.py`**: Bipartite causal graph generation using multi-resolution Granger tests.
- **`pipeline/step7_causal_discovery.py`**: Machine learning extension for non-linear causal discovery using HistGradientBoosting.
- **`pipeline/step8_trading_strategy.py`**: Portfolio backtesting simulator and 2D Z-Score parameter optimizer.
- **`pipeline/run_pipeline.py`**: Master pipeline orchestrator.

---

## 🚀 Getting Started & Execution

### Prerequisites

Install the required dependencies:
```bash
pip install pandas numpy scikit-learn pyarrow statsmodels networkx openai jinja2 matplotlib seaborn
```

Ensure your Mistral API key is configured in your environment variables:
```bash
export MISTRAL_API_KEY="your-api-key-here"
```

### Data Placement

Ensure the raw SQLite databases are placed in a `Donnees_Brutes` directory at the project root:
1. `polymarket_student_train_2025.sqlite3`
2. `sp100_2025_1min_bars.sqlite3`
3. `sp100_2025_q4_1min_quotes_partial.sqlite3`

*Note: The pipeline automatically falls back to parent directories or looks for pre-computed Parquet files in `Donnees_Netoyees` or `STRATEGIES` if the raw databases are not present in the local directory.*

### Running the Pipeline

To run the complete data loading, audit, selection funnel, feature generation, and causal graph steps:
```bash
python -m pipeline.run_pipeline
```

To run the out-of-sample backtest simulation and optimization:
```bash
python -m pipeline.step8_trading_strategy
```
