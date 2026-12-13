"""Run:  python check_pinecone.py     - tells you in 10 seconds why retrieval/evaluation returns nothing."""
import sys
import config, database as db

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ok = lambda b: "OK  " if b else "FAIL"
print(f"{ok(bool(config.PINECONE_API_KEY))} PINECONE_API_KEY set | index '{config.PINECONE_INDEX}' ({config.PINECONE_CLOUD}/{config.PINECONE_REGION})")
db.init()
try:
    import retriever
    retriever._index()
    stats = retriever.index_stats()
except Exception as e:
    sys.exit(f"FAIL cannot reach Pinecone: {type(e).__name__}: {e}")
print(f"{ok(True)} connected. Namespaces in Pinecone: {stats or 'none (index is EMPTY)'}")
bad = 0
for p in db.q("SELECT id, name FROM patients ORDER BY id"):
    h = retriever.index_health(p["id"])
    print(f"{ok(h['ok'])} patient {p['id']} ({p['name']}): {h['documents']} document(s) in SQLite -> {h['vectors']} vector(s) in Pinecone")
    if not h["ok"]:
        bad += 1
        continue
    if h["documents"]:
        hits = retriever.search_patient("What medicines do I take?", p["id"], mode="dense", min_score=-99)
        print(f"     sample search: {len(hits)} hit(s)" + (f" | top: {hits[0]['text'][:90]!r}" if hits else ""))
print(f"{ok(stats.get('kb', 0) > 0)} guideline KB vectors: {stats.get('kb', 0)}")
if bad:
    print("\nVERDICT: documents are in the app database but NOT in Pinecone -> every retrieval metric is 0.\n"
          "FIX:     python -c \"import retriever; print(retriever.rebuild_all_indexes(), 'documents re-indexed')\"\n"
          "         (or open the app and press 'Re-index my records into Pinecone')")
else:
    print("\nVERDICT: index looks healthy. If scores are still 0, check that eval_set.json patient_id matches your patient and that each 'relevant' text really occurs in your documents.")
