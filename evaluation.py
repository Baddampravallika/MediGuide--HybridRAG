"""Offline evaluation. Usage: python evaluation.py [eval_set.json] [--generate]     (file defaults to eval_set.json next to this script)
eval_set.json: [{"patient_id":1,"question":"...","relevant":["Metformin 500"],"reference":"optional gold answer"}]
`relevant` = substrings that must appear in retrieved chunks. Reports Precision@k, Recall@k, MRR, nDCG for dense / bm25 /
hybrid / hybrid+rerank (ablation), and with --generate: faithfulness, answer relevance, answer correctness."""
import json, math, re, sys
from pathlib import Path
import numpy as np
import database as db, rag, retriever


NEGATIVES = ["What is the capital of France?", "How do I bake a chocolate cake?", "Who won the last football world cup?",
             "Explain how a car engine works.", "What is the price of gold today?"]
EVAL_K = 3


def keys_from_reference(ref):
    """No automatic pseudo-labeling: gold passage labels must be reviewed and supplied explicitly."""
    return []


def _hits(chunks, rel):
    return [[i for i, r in enumerate(rel) if r.lower() in c["text"].lower()] for c in chunks]


def retrieval_metrics(chunks, rel, n_relevant_in_index=None, k=EVAL_K):
    """Fixed-cutoff metrics. Missing results count as non-relevant in precision@k."""
    h = _hits(chunks[:k], rel)
    flags = [bool(x) for x in h]
    covered = {i for x in h for i in x}
    rr = next((1 / (n + 1) for n, f in enumerate(flags) if f), 0.0)
    dcg = sum(f / math.log2(n + 2) for n, f in enumerate(flags))
    # ideal ranking = every chunk that contains the fact ranked first (at most k of them), so nDCG can never exceed 1
    ideal_hits = max(sum(flags), min(n_relevant_in_index, k)) if n_relevant_in_index is not None else sum(flags)
    idcg = sum(1 / math.log2(n + 2) for n in range(ideal_hits))
    return {"precision@k": sum(flags) / k,
            "max p@k": float("nan") if n_relevant_in_index is None else min(n_relevant_in_index, k) / k,
            "p@1": float(flags[0]) if flags else 0.0,
            "p@3": sum(flags) / k,
            "recall@k": len(covered) / max(len(rel),1),
            "mrr": rr,
            "ndcg": dcg / idcg if idcg else 0.0}


def _tokens(t):
    return set(re.findall(r"[a-z0-9]+", (t or "").lower()))


def answer_relevance_of_passages(target, chunks, k=EVAL_K):
    """RETRIEVER 'answer relevance': how close the retrieved passages are, in meaning, to the answer that is wanted.
    Mean cosine similarity between the gold reference answer (the question itself if no reference was written) and each of the
    top-k retrieved passages. High = the passages contain the kind of content the answer needs. NaN when nothing was retrieved."""
    texts = [c["text"] for c in chunks[:k]]
    if not texts or not target:
        return float("nan")
    e = retriever.embed([target] + texts)
    return float(np.mean([np.dot(e[0], x) for x in e[1:]]))


def answer_completeness(answer, relevant):
    """GENERATOR 'answer completeness': share of the labelled key facts (the `relevant` list of the question) that the answer
    mentions. A fact counts as covered when every word/number of it appears in the answer (so 'Metformin 500' is covered by
    'Metformin 500 mg'). 1.0 = the answer leaves nothing out; NaN when the question has no labelled facts."""
    facts = [str(r) for r in (relevant or []) if str(r).strip()]
    if not facts:
        return float("nan")
    a = _tokens(answer)
    return sum(1 for f in facts if _tokens(f) <= a) / len(facts)


def _index_texts(pid):
    """Lower-cased text of every chunk stored for this patient (to count how many chunks contain a fact). None if unavailable."""
    try:
        return retriever.patient_texts(pid)
    except Exception:
        return None


def _mean(vals):
    vals = [v for v in vals if v == v]                                     # drop NaN
    return float(np.mean(vals)) if vals else float("nan")


def cos(a, b):
    ea = retriever.embed([a, b])
    return float(np.dot(ea[0], ea[1]))


MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
MODE_NAMES = {"dense": "Embeddings only", "bm25": "Keyword (BM25) only", "hybrid": "Hybrid (RRF fusion)", "hybrid_rerank": "Hybrid + reranker (MediGuide)"}


def prepare(data):
    """Only score examples with explicit, manually checked `relevant` passage substrings."""
    return [d for d in data if isinstance(d.get("relevant"), list) and any(str(x).strip() for x in d["relevant"])]


def compute(data, generate=False, progress=None):
    """Scores the retriever (and, if generate=True, the answer generator). Returns a plain dict the app / CLI can show:
    {"n", "retrieval": [{"mode", "name", "precision@k", "recall@k", "mrr", "ndcg"}], "abstention": float,
     "generation": {"faithfulness", "answer_relevance", "correctness", "rows": [...]} | None}"""
    scored = prepare(data)
    for p in sorted({d["patient_id"] for d in scored}):                       # an empty index would silently score 0 on everything
        h = retriever.index_health(p)
        if not h["ok"]:
            raise retriever.IndexEmptyError(retriever.empty_index_message(p, h))
    steps = len(MODES) * len(scored) + (len(data) if generate else 0) + 1
    done = [0]

    def tick(msg):
        done[0] += 1
        if progress:
            progress(min(done[0] / steps, 1.0), msg)

    out = {"n": len(data), "n_scored": len(scored), "retrieval": [], "abstention": None, "generation": None, "generation_errors": []}
    texts = {pid: _index_texts(pid) for pid in {d["patient_id"] for d in scored}}
    n_rel = {}                                                             # question -> number of chunks in the index that contain the fact
    for i, d in enumerate(scored):
        t = texts.get(d["patient_id"])
        n_rel[i] = None if t is None else sum(any(r.lower() in c for r in d["relevant"]) for c in t)
    for mode in MODES:
        ms = []
        for i, d in enumerate(scored):
            chunks = retriever.search_patient(d["question"], d["patient_id"], mode=mode, min_score=-99, top_n=3)
            m = retrieval_metrics(chunks, d["relevant"], n_rel[i])
            m["answer relevance"] = answer_relevance_of_passages(d.get("reference") or d["question"], chunks)
            ms.append(m)
            tick(f"Retriever: {MODE_NAMES[mode]}")
        row = {"mode": mode, "name": MODE_NAMES[mode]}
        for k in ms[0]:
            v = _mean([m[k] for m in ms])
            if v == v:                                                     # leave a column out entirely if it could not be computed
                row[k] = v
        out["retrieval"].append(row)
    pid = data[0]["patient_id"]
    out["abstention"] = float(np.mean([len(retriever.search_patient(q, pid)) == 0 for q in NEGATIVES]))   # default relevance floor applies
    tick("Abstention test")
    if generate:
        rows = []
        for d in data:
            try:
                r = rag.answer(d["patient_id"], d["question"], log=False)      # log=False: evaluation never writes into the patient's chat
                if r["blocked"]:
                    continue
                # Only the patient-specific part of an answer is fact-checked (the labelled 'general information' part is not in the
                # records by design), and it is judged against everything the model was shown ([P] record + [R#] passages + [K#]).
                rec = r.get("record_answer") if "record_answer" in r else r["answer"]
                ctx = "\n\n".join(r.get("context_parts") or r["contexts"])
                f, _ = rag.judge_faithfulness(rec, ctx) if rec else (None, [])
                rows.append({"question": d["question"], "answer": r["answer"][:300],
                             "faithfulness": float("nan") if f is None else float(f),     # None = the judge call itself failed
                             "answer_relevance": cos(d["question"], r["answer"]),
                             "correctness": cos(d["reference"], r["answer"]) if d.get("reference") else float("nan"),
                             "completeness": answer_completeness(r["answer"], d.get("relevant"))})
            except Exception as e:                                             # one failing question must not lose the whole run
                out["generation_errors"].append(f"{d['question'][:60]} -> {type(e).__name__}: {e}")
                print("evaluation: generator failed on", d["question"][:60], "->", type(e).__name__, e, flush=True)
            tick("Generator: " + d["question"][:50])
        if rows:
            out["generation"] = {k: _mean([x[k] for x in rows]) for k in ("faithfulness", "answer_relevance", "correctness", "completeness")}
            out["generation"]["rows"] = rows
    return out


def run(path, generate=False):
    data = json.load(open(path, encoding="utf-8-sig"))
    db.init()                                                              # a fresh folder has no tables yet
    for pid in sorted({d["patient_id"] for d in data}):
        if not db.q("SELECT id FROM documents WHERE patient_id=?", (pid,)):
            sys.exit(f"Patient id {pid} (from {Path(path).name}) has no uploaded documents. Log in, upload a prescription/report, "
                     f"then set the right patient_id in the file (or run make_eval_set.py <patient_id>).")
    if not prepare(data):
        sys.exit("No question has an explicit `relevant` list. Add manually verified passage text to eval_set.json or use Build from my records.")
    try:
        res = compute(data, generate)
    except retriever.IndexEmptyError as err:
        sys.exit(str(err))
    print(f"{res['n']} questions, {res['n_scored']} usable for retrieval scores\n")
    for r in res["retrieval"]:
        print(f"{r['mode']:14s}", {k: round(v, 3) for k, v in r.items() if k not in ("mode", "name")})
    print("  (answer relevance = how close the retrieved passages are to the wanted answer; completeness = share of key facts the answer mentions)")
    print("  (max p@k = highest precision@k possible: chunks containing the fact / k. precision close to it = the retriever is doing all it can.)")
    print("abstention on out-of-scope questions:", round(res["abstention"], 3))
    if res["generation"]:
        print("generation", {k: round(v, 3) for k, v in res["generation"].items() if k != "rows"})
    for e in res["generation_errors"]:
        print("  generator FAILED:", e)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run(args[0] if args else str(Path(__file__).parent / "eval_set.json"), "--generate" in sys.argv)
