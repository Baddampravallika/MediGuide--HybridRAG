"""Evaluate MediGuide with RAGAS from the terminal (no website needed). Scores are printed and saved to CSV/JSON.

    python ragas_eval.py                       # uses eval_set.json
    python ragas_eval.py my_questions.json     # another file
    python ragas_eval.py --limit 3             # quick smoke test on the first 3 questions

eval_set.json: [{"patient_id": 1, "question": "...", "reference": "gold answer (needed for recall/precision/correctness)"}]

Needs: OPENAI_API_KEY in .env, and   python -m pip install ragas langchain-openai
(written for the ragas 0.2 API; if your version differs:  python -m pip install "ragas==0.2.15")
"""
import argparse, json, sys, time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):                    # Windows PowerShell safe output
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config

HERE = Path(__file__).parent


def collect(items, limit=None):
    """Run the real chatbot on every question and gather what RAGAS needs. Nothing is written to chat history."""
    import rag, retriever
    for p in sorted({d["patient_id"] for d in items}):
        h = retriever.index_health(p)
        if not h["ok"]:
            sys.exit(retriever.empty_index_message(p, h))
    rows, skipped = [], []
    for n, d in enumerate(items[:limit] if limit else items, 1):
        print(f"[{n}/{len(items[:limit] if limit else items)}] {d['question']}")
        r = rag.answer(d["patient_id"], d["question"], log=False)
        if r.get("blocked"):
            skipped.append((d["question"], "blocked by guardrail / no API key")); continue
        # score the patient-specific, fact-checked part; the general-information part is not in the records by design
        rows.append({"user_input": d["question"], "response": r.get("record_answer") or r["answer"],
                     "retrieved_contexts": r["context_parts"], "reference": d.get("reference") or ""})
    return rows, skipped


def build_metrics(has_reference):
    from ragas.metrics import Faithfulness, ResponseRelevancy
    metrics = [Faithfulness(), ResponseRelevancy()]
    if has_reference:
        from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall, FactualCorrectness
        metrics += [LLMContextPrecisionWithReference(), LLMContextRecall(), FactualCorrectness()]
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file", nargs="?", default=str(HERE / "eval_set.json"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--judge", default=None, help="judge model (default: LLM_MODEL from .env, e.g. gpt-4o-mini)")
    a = ap.parse_args()

    if not config.OPENAI_API_KEY:
        sys.exit("OPENAI_API_KEY missing - put it in .env (RAGAS needs an LLM judge).")
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.run_config import RunConfig
    except ImportError as e:
        sys.exit(f"{e}\nInstall:  python -m pip install ragas langchain-openai\n"
                 'If it still fails on a newer ragas:  python -m pip install "ragas==0.2.15"')

    items = json.loads(Path(a.eval_file).read_text(encoding="utf-8"))
    rows, skipped = collect(items, a.limit)
    if not rows:
        sys.exit("No answerable questions to evaluate.")
    has_ref = all(r["reference"] for r in rows)
    if not has_ref:
        print("\nNote: some questions have no 'reference' -> only faithfulness & answer relevancy are scored.")
        for r in rows: r.pop("reference")

    judge = a.judge or config.LLM_MODEL
    print(f"\nScoring {len(rows)} answers with RAGAS (judge: {judge}) ...")
    result = evaluate(dataset=EvaluationDataset.from_list(rows), metrics=build_metrics(has_ref),
                      llm=LangchainLLMWrapper(ChatOpenAI(model=judge, temperature=0, api_key=config.OPENAI_API_KEY)),
                      embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small", api_key=config.OPENAI_API_KEY)),
                      run_config=RunConfig(max_workers=4, timeout=180), raise_exceptions=False)

    df = result.to_pandas()
    score_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")
                  and str(df[c].dtype) != "object"]
    import pandas as pd
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
    df["question"] = df["user_input"].str.slice(0, 55)
    print("\n=== Per-question scores ===")
    print(df[["question"] + score_cols].round(3).to_string(index=False))
    means = {c: round(float(df[c].mean()), 3) for c in score_cols}
    print("\n=== Average scores (0-1, higher is better) ===")
    for k, v in means.items():
        print(f"  {k:32s} {v:.3f}")
    for q, why in skipped:
        print(f"  skipped: {q!r} ({why})")

    out = HERE / "data" / "eval_runs"; out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    df.drop(columns=["question"]).to_csv(out / f"ragas_{stamp}.csv", index=False, encoding="utf-8")
    (out / f"ragas_{stamp}.json").write_text(json.dumps({"judge": judge, "n": len(rows), "scores": means}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out / f'ragas_{stamp}.csv'}  (open it in the editor to read every answer + context)")


if __name__ == "__main__":
    main()
