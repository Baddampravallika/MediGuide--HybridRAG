# MediGuide – patient-aware hybrid RAG assistant

## Run on Windows
1. Install Python 3.10–3.12 (recommended for ML dependency compatibility).
2. Open Command Prompt in this folder.
3. Run `py -m venv .venv` then `.venv\Scripts\activate`.
4. Run `python -m pip install --upgrade pip` and `pip install -r requirements.txt`.
5. Copy `.env.example` to `.env` and add your OpenAI API key and your Pinecone API key (create one free at https://app.pinecone.io). No Gmail/email credentials are required or collected.
6. Run `streamlit run app.py`.

## Vector store: Pinecone
Chroma was replaced by Pinecone (serverless). On first run the app creates the index `PINECONE_INDEX` (cosine, dimension taken from the embedding model = 768 for bge-base-en-v1.5).
- One index, one **namespace per patient** (`patient-<id>`) plus a `kb` namespace for the guideline knowledge base. `patient_id` is also stored in metadata and applied in every query filter.
- Pinecone does not store documents, so each chunk's text is saved in the `text` metadata field.
- BM25 needs all chunks of a namespace, so they are listed/fetched once and cached in memory until the next upload/delete.
- Pinecone is eventually consistent: a freshly uploaded document can take a second or two to become searchable.
- **Migrating existing data:** run `python -c "import retriever; print(retriever.rebuild_all_indexes(), 'documents re-indexed')"` once. It re-embeds everything stored in SQLite into Pinecone. The old `data/chroma` folder is no longer used and can be deleted.
- If you change `EMBED_MODEL` to one with a different dimension, point `PINECONE_INDEX` at a new name (the app refuses to reuse an index with the wrong dimension).

## Calendar-only reminders
Generate the timetable, then download `mediguide.ics` from the Timetable tab. Import that file into Google Calendar, Apple Calendar or Outlook. Set calendar notifications to alert at event time. MediGuide does not send emails or connect to Gmail. Calendar alerts after import are controlled by your calendar application.

## Retrieval pipeline
Patient-isolated document retrieval uses query intent classification, optional document-type filtering with safe fallback, dense embeddings + BM25, Reciprocal Rank Fusion, MedCPT cross-encoder reranking, and near-duplicate suppression. The defaults are starting points, not guaranteed precision improvements. The first run downloads the embedding and reranker models. Rebuild/re-upload the vector index after changing embedding models or chunking.

## Evaluation (important)
Use manually verified relevance labels. `eval_set.json` rows should contain `patient_id`, `question`, and `relevant` (a list of exact phrases/facts that must appear in relevant retrieved passages); `reference` is optional for answer evaluation. Do not use capitalized words automatically extracted from a reference answer as relevance ground truth.

Run `python evaluation.py` for retrieval metrics. The dashboard reports fixed Precision@3 (missing results count as non-relevant), Recall@3, MRR and nDCG. Compare methods on the same questions and same index. Do not compare Precision@3 with an earlier Precision@6. Adjust `MIN_RERANK_SCORE` only after plotting score distributions and checking false positives/false negatives.

`python make_eval_set.py <patient_id>` creates starter questions from structured patient records; review and improve their `relevant` labels manually before treating scores as reliable.

## Safety
MediGuide is an informational prototype, not a medical device. Review extracted medicine names, strengths, doses and times against the original prescription. Do not use generated diet/activity suggestions as a substitute for clinician advice. Protect the database and uploaded health records.
\n## Knowledge-base file\nThe supplied archive did not include `kb/guidelines.json`, although the planner and retriever load it at startup. This corrected bundle includes a valid empty `{}` placeholder so the application can import without that missing-file crash. It contains **no clinical guidance**, so guideline-based diet/activity suggestions and KB retrieval remain empty until you add your reviewed guideline entries to this file. Do not treat the placeholder as medical advice.\n

## Troubleshooting: every retrieval score is 0
Cause: your documents are in the app database (SQLite) but **Pinecone holds no vectors for them** - typically because they were uploaded while Chroma was in use, or `PINECONE_INDEX` / the API key changed. Every search then returns nothing, so precision, recall, MRR and nDCG are all 0.
1. Run `python check_pinecone.py` - it prints, per patient, how many documents are in SQLite versus vectors in Pinecone, and gives a verdict.
2. Fix: press **🔄 Re-index my records into Pinecone** in the app (it appears automatically when the index is empty), or run
   `python -c "import retriever; print(retriever.rebuild_all_indexes(), 'documents re-indexed')"` once.
3. The Evaluation tab and `evaluation.py` / `ragas_eval.py` now stop with this explanation instead of printing zeros.
New uploads wait until Pinecone makes the vectors searchable (it is eventually consistent), so asking right after an upload no longer returns nothing.
