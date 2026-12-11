import os
import re
import json
import urllib.request
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils.config import TABLES_DIR, REFERENCE_DIR
from src.visualization.network_plots import STRESS_PERIODS

NCI_COL = "fragility_index"
THRESHOLD = 2.0
TOP_K = 3
LOOKBACK = 60
LOOKAHEAD = {"1": 0, "2": -1}.get(os.environ.get("RAG_STRICT"), 15)
TAU_DAYS = 20
ALPHA = 0.3
BETA = 0.2
BETAS = [0.1, 0.2, 0.3, 0.5]
PRIOR = {"global_shock": 1.0, "domestic_shock": 1.0, "pandemic": 1.0, "sector_credit": 1.0,
         "geopolitical": 1.0, "election": 0.5, "domestic_policy": 0.0, "monetary": 0.0}
MODES = ["date", "text", "hybrid", "prior"]
BACKEND = os.environ.get("RAG_BACKEND", "template")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
CITE_RE = re.compile(r"\[([A-Za-z]+\d*)\]")

PHRASES = {
    "z_avg_corr": "broad market-wide sell-off with stocks falling together",
    "z_between_sector": "contagion across sectors, sectors moving together",
    "z_absorption": "risk concentrated in a single common factor, panic",
    "z_lambda_share": "dominant market-wide shock, global crash",
}


def load_data():
    ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    ev = pd.read_csv(os.path.join(REFERENCE_DIR, "events.csv"), parse_dates=["date"])
    if os.environ.get("RAG_EXCLUDE_MARKET") == "1":
        ev = ev[ev["event_type"] != "market_move"].reset_index(drop=True)
    ev["stress_period"] = ev["stress_period"].fillna("")
    ev["text"] = ev["title"] + ". " + ev["description"] + ". " + ev["category"].str.replace("_", " ")
    return ind, ev


def signature(row):
    parts = [PHRASES[c] for c in PHRASES if c in row and row[c] > 1.5]
    if "z_mst_length" in row and row["z_mst_length"] < -1.5:
        parts.append("network contraction, all stocks tightly linked")
    return "; ".join(parts) if parts else "moderate rise in market coupling"


def scores(date, sig, ev, vec, X, mode, beta=BETA):
    lag = (date - ev["date"]).dt.days
    in_window = (lag >= -LOOKAHEAD) & (lag <= LOOKBACK)
    date_score = np.exp(-np.abs(lag) / TAU_DAYS)
    text_score = cosine_similarity(vec.transform([sig]), X).ravel()
    if mode == "date":
        return np.where(in_window, date_score, -1)
    if mode == "text":
        return text_score
    hybrid = (1 - ALPHA) * date_score + ALPHA * text_score
    if mode == "prior":
        hybrid = hybrid + beta * ev["category"].map(PRIOR).fillna(0.5).values
    return np.where(in_window, hybrid, -1)


def retrieve(date, sig, ev, vec, X, mode="prior", k=TOP_K):
    s = scores(date, sig, ev, vec, X, mode)
    top = [i for i in np.argsort(-s)[:k] if s[i] > -1]
    return ev.iloc[top]


def prompt_text(start, end, peak_date, peak, sig, hits):
    ctx = "\n".join(f"- [{r.event_id}] {r.date.date()}: {r.title}. {r.description}" for r in hits.itertuples())
    return (f"You are a financial analyst. Between {start.date()} and {end.date()}, the Network Coupling Index "
            f"of the Indian equity market (NIFTY 50) peaked at z = {peak:.2f} on {peak_date.date()}.\n"
            f"Structural signature: {sig}.\nRetrieved events:\n{ctx}\n\n"
            "In 3-4 sentences, explain the most likely driver of this rise in market coupling, citing event IDs "
            "in square brackets exactly as given. Use only the events listed and respect their dates. "
            "If none plausibly explains it, say the cause is uncertain.")


def generate(start, end, peak_date, peak, sig, hits):
    if hits.empty:
        return f"NCI peaked at z = {peak:.2f}; no event was retrieved, so the cause is uncertain."
    if BACKEND == "ollama":
        body = json.dumps({"model": OLLAMA_MODEL, "prompt": prompt_text(start, end, peak_date, peak, sig, hits),
                           "stream": False, "options": {"temperature": 0}}).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["response"].strip()
    if BACKEND == "gemini":
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt_text(start, end, peak_date, peak, sig, hits)).text.strip()
    top = hits.iloc[0]
    others = "; ".join(f"[{r.event_id}] {r.title}" for r in hits.iloc[1:].itertuples())
    return (f"NCI peaked at z = {peak:.2f} on {peak_date.date()} ({sig}). The most likely driver is "
            f"[{top.event_id}] {top.title} ({top.date.date()}). Related context: {others or 'none'}.")


def faithfulness(text, hits):
    cited = set(CITE_RE.findall(text))
    invented = cited - set(hits["event_id"])
    return sorted(cited), sorted(invented)


def episodes(ind):
    flag = ind[NCI_COL] > THRESHOLD
    eps, start, prev = [], None, None
    for d, f in flag.items():
        if f and start is None:
            start = d
        if not f and start is not None:
            eps.append((start, prev))
            start = None
        prev = d
    if start is not None:
        eps.append((start, prev))
    return eps


def rank_row(d, truth, sig, ev, vec, X, modes, beta):
    row = {}
    for mode in modes:
        s_ = scores(d, sig, ev, vec, X, mode, beta)
        order = list(ev["event_id"].iloc[np.argsort(-s_)])
        ranks = [order.index(t) + 1 for t in truth if t in order]
        best = min(ranks) if ranks else len(order)
        row[f"{mode}_hit@1"] = int(best == 1)
        row[f"{mode}_hit@3"] = int(best <= 3)
        row[f"{mode}_rr"] = round(1 / best, 3)
    return row


def evaluate(ind, ev, vec, X, modes=MODES, beta=BETA):
    rows = []
    for name, (s, e) in STRESS_PERIODS.items():
        truth = set(ev.loc[ev["stress_period"] == name, "event_id"])
        seg = ind.loc[s:e, NCI_COL].dropna()
        if not truth or seg.empty:
            continue
        d = seg.idxmax()
        rows.append({"period": name, **rank_row(d, truth, signature(ind.loc[d]), ev, vec, X, modes, beta)})
    return pd.DataFrame(rows)


def evaluate_objective(ind, ev, vec, X, modes=MODES, beta=BETA):
    path = os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    eps = pd.read_csv(path, parse_dates=["peak_date", "end_date"])
    eps = eps[(eps["nci_available"].astype(str) == "True") & (eps["cause_event_ids"].fillna("").astype(str) != "")]
    rows = []
    for r in eps.itertuples():
        truth = {t.strip() for t in str(r.cause_event_ids).split(";") if t.strip()}
        seg = ind.loc[r.peak_date:r.end_date, NCI_COL].dropna()
        if seg.empty:
            continue
        d = seg.idxmax()
        rows.append({"period": f"{r.episode_id} {r.label}",
                     **rank_row(d, truth, signature(ind.loc[d]), ev, vec, X, modes, beta)})
    return pd.DataFrame(rows)


def summarise(tab, modes):
    return pd.DataFrame({m: {"hit@1": tab[f"{m}_hit@1"].mean(), "hit@3": tab[f"{m}_hit@3"].mean(),
                             "MRR": tab[f"{m}_rr"].mean()} for m in modes}).T.round(2)


def report(title, tab, fname):
    if tab.empty:
        print(f"\n{title}: no labelled cases yet.")
        return
    print(f"\n{title} (n = {len(tab)}), reciprocal rank of the true cause:")
    print(tab[["period"] + [f"{m}_rr" for m in MODES]].to_string(index=False))
    print(summarise(tab, MODES).to_string())
    tab.to_csv(os.path.join(TABLES_DIR, fname), index=False)


def main():
    ind, ev = load_data()
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(ev["text"])
    print(f"Backend: {BACKEND} | knowledge base: {len(ev)} events | prior beta = {BETA} (fixed in advance)\n")

    out = []
    for s, e in episodes(ind):
        seg = ind.loc[s:e, NCI_COL]
        d, peak = seg.idxmax(), seg.max()
        sig = signature(ind.loc[d])
        hits = retrieve(d, sig, ev, vec, X)
        text = generate(s, e, d, peak, sig, hits)
        cited, invented = faithfulness(text, hits)
        out.append({"start": s.date(), "end": e.date(), "peak_date": d.date(), "peak_nci": round(peak, 2),
                    "retrieved": ", ".join(hits["event_id"]), "cited": ", ".join(cited),
                    "invented": ", ".join(invented), "faithful": int(not invented), "explanation": text})
        print(f"=== {s.date()} to {e.date()} (peak {peak:.2f}) [{'OK' if not invented else invented}] ===\n{text}\n")
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(TABLES_DIR, f"rag_explanations_{BACKEND}.csv"), index=False)
    print(f"Faithfulness ({BACKEND}): {res['faithful'].mean():.2f}")

    curated = evaluate(ind, ev, vec, X)
    objective = evaluate_objective(ind, ev, vec, X)
    report("Curated stress periods", curated, "rag_retrieval_eval.csv")
    report("Objective drawdown episodes", objective, "rag_retrieval_eval_objective.csv")

    combined = pd.concat([curated, objective], ignore_index=True)
    if not combined.empty:
        print(f"\nCombined (n = {len(combined)}):")
        print(summarise(combined, MODES).to_string())
        sens = {f"beta={b}": summarise(pd.concat([evaluate(ind, ev, vec, X, ("prior",), b),
                                                  evaluate_objective(ind, ev, vec, X, ("prior",), b)]),
                                       ["prior"]).iloc[0] for b in BETAS}
        print("\nSensitivity of the prior weight (combined):")
        print(pd.DataFrame(sens).T.to_string())
        pd.DataFrame(sens).T.to_csv(os.path.join(TABLES_DIR, "rag_prior_sensitivity.csv"))


if __name__ == "__main__":
    main()