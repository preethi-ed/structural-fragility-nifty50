# Structural Fragility in the Indian Equity Market

M.Tech thesis code (AI & DSE, IIT Patna): a real-time monitor of
market stress built from correlation networks of NIFTY 50 stocks,
with a RAG layer that explains index spikes.

## Pipeline
1. Data: daily prices for NIFTY 50 constituents, 2015–2026, cleaned
   and converted to log returns
2. Networks: rolling 60-day Pearson correlations (step 5 days),
   distance d = √(2(1−ρ)), minimum spanning tree
3. Indicators: MST length, absorption ratio, correlation statistics
4. Index: past-only z-scores averaged into one fragility index (NCI)
5. Validation: objective episodes, AUC vs India VIX, placebo test,
   bootstrap CIs, temporal split, ablation
6. RAG: retrieves catalogued market events to explain NCI spikes

## Setup
```
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

## Run order
```
python run_data_pipeline.py
python run_networks.py
python run_indicators.py
python run_enhanced_index.py
python detect_episodes.py
python validate_objective.py
python run_validation.py
python run_bootstrap.py
python run_forward_test.py
python run_robustness.py
python run_ablation.py
python run_rag.py          # needs Ollama running locally
python make_thesis_figures.py
```

## Outputs
- `tables/`: validation, bootstrap, ablation and RAG results
- `figures/`: thesis figures

Raw price data isn't included; `run_data_pipeline.py` downloads it.

Author: Preethi S Ratheesh