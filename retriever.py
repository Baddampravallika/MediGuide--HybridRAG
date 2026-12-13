"""Patient-scoped retrieval: intent-aware metadata filter -> dense + BM25 -> RRF -> medical cross-encoder.
Evaluate with manually labelled relevant passages before changing thresholds/models."""
import functools, hashlib, json, re
import numpy as np
import config

QPREFIX = "Represent this sentence for searching relevant passages: "
ABBREV = {"bp":"blood pressure", "htn":"hypertension", "dm":"diabetes mellitus", "t2dm":"type 2 diabetes",
"hba1c":"glycated hemoglobin", "a1c":"glycated hemoglobin", "fbs":"fasting blood sugar", "ppbs":"postprandial blood sugar",
"ldl":"low density lipoprotein cholesterol", "hdl":"high density lipoprotein cholesterol", "tsh":"thyroid stimulating hormone",
"hb":"hemoglobin", "rx":"prescription", "bd":"twice daily", "tds":"three times daily", "od":"once daily",
"hs":"bedtime", "sos":"as needed", "tab":"tablet", "cap":"capsule", "gerd":"acid reflux", "ckd":"chronic kidney disease", "bmi":"body mass index"}

# Filter only when the question clearly asks for a document class. Unknown intent keeps all patient documents.
INTENT_TERMS = {
 "prescription": ("medicine", "medication", "tablet", "capsule", "dose", "dosage", "prescribed", "prescription", "drug", "when should i take", "frequency"),
 "lab_report": ("lab", "test result", "hba1c", "a1c", "glucose", "cholesterol", "creatinine", "hemoglobin", "tsh", "ldl", "hdl", "report value"),
 "discharge_summary": ("discharge", "hospital stay", "admitted", "discharge summary"),
}

def classify_query(q):
    t = (q or "").lower()
    matches = [kind for kind, terms in INTENT_TERMS.items() if any(term in t for term in terms)]
    return matches[0] if len(matches) == 1 else None

@functools.lru_cache(1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)

@functools.lru_cache(1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)

# ---------------------------------------------------------------------------------------------
# Pinecone vector store (replaces Chroma).
# One serverless index, one namespace per patient ("patient-<id>") + one for the guideline KB ("kb").
# Namespaces give hard patient isolation; patient_id is ALSO kept in metadata and in every query filter.
# Pinecone stores no documents, so the chunk text is kept in metadata["text"] (chunks are ~480 chars).
# ---------------------------------------------------------------------------------------------
KB_NS = "kb"

def _ns_patient(pid): return f"patient-{int(pid)}"

@functools.lru_cache(1)
def _index():
    import time
    from pinecone import Pinecone, ServerlessSpec
    if not config.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set - add it to your .env file.")
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    dim = int(_embedder().get_sentence_embedding_dimension())          # 768 for bge-base-en-v1.5
    if not pc.has_index(config.PINECONE_INDEX):
        pc.create_index(name=config.PINECONE_INDEX, dimension=dim, metric="cosine",
                        spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION))
        while not pc.describe_index(config.PINECONE_INDEX).status["ready"]:
            time.sleep(1)
    else:
        have = int(pc.describe_index(config.PINECONE_INDEX).dimension)
        if have != dim:
            raise RuntimeError(f"Pinecone index '{config.PINECONE_INDEX}' has dimension {have} but EMBED_MODEL outputs {dim}. "
                               "Use a new PINECONE_INDEX name or delete the old index.")
    return pc.Index(config.PINECONE_INDEX)

class IndexEmptyError(RuntimeError):
    """The documents are stored in the app database but Pinecone holds no vectors for them (uploaded before Pinecone was set up,
    or a different PINECONE_INDEX / key is in use). Every search then returns nothing, so every retrieval score is 0."""


def _wait_visible(ns, ids, timeout=20):
    """Pinecone is eventually consistent: a new vector may not be searchable for a few seconds. Wait until the last one can be fetched."""
    import time
    t0, probe = time.time(), ids[-1:]
    while probe and time.time() - t0 < timeout:
        try:
            if _index().fetch(ids=probe, namespace=ns).vectors:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _upsert(ns, ids, texts, vectors, metas):
    idx = _index()
    recs = [{"id": i, "values": v, "metadata": {**m, "text": t}} for i, t, v, m in zip(ids, texts, vectors, metas)]
    for b in range(0, len(recs), 100):
        idx.upsert(vectors=recs[b:b + 100], namespace=ns)
    _wait_visible(ns, ids)
    _corpus_cache.pop(ns, None)

def _list_ids(ns, prefix=None):
    """
    Return Pinecone vector IDs as plain strings.

    Pinecone SDK versions return different shapes from Index.list():
    a page of ListItem objects, a ListResponse with `.vectors`, or
    an iterable of pages. Index.fetch() accepts only string IDs, so
    normalize every supported shape here.
    """
    from collections.abc import Iterable

    response = (
        _index().list(prefix=prefix, namespace=ns)
        if prefix
        else _index().list(namespace=ns)
    )

    def flatten(value):
        # A raw ID (some SDK versions yield strings directly).
        if isinstance(value, str):
            yield value
            return

        # Dictionary-shaped response/page/item.
        if isinstance(value, dict):
            if isinstance(value.get("id"), str):
                yield value["id"]
                return
            if "vectors" in value:
                yield from flatten(value["vectors"])
                return
            if "ids" in value:
                yield from flatten(value["ids"])
                return
            raise TypeError(
                "Unsupported dictionary returned by Pinecone Index.list(); "
                "expected an 'id', 'vectors', or 'ids' field."
            )

        # Pinecone ListItem / Vector objects expose the ID as `.id`.
        item_id = getattr(value, "id", None)
        if isinstance(item_id, str):
            yield item_id
            return

        # Paginated response objects commonly expose `.vectors`.
        page_vectors = getattr(value, "vectors", None)
        if page_vectors is not None:
            yield from flatten(page_vectors)
            return

        page_ids = getattr(value, "ids", None)
        if page_ids is not None:
            yield from flatten(page_ids)
            return

        # Generators, lists, tuples, and other iterable page containers.
        if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
            for child in value:
                yield from flatten(child)
            return

        raise TypeError(
            "Unsupported item returned by Pinecone Index.list(): "
            f"{type(value).__name__}. Expected a string ID, a ListItem "
            "with a string `.id`, or a page containing vectors/ids."
        )

    # The response itself may be a generator of pages or a single page.
    return list(dict.fromkeys(flatten(response)))


_corpus_cache = {}
def _corpus(ns):
    """All chunks of a namespace as (ids, texts, metas). Needed for BM25 (Pinecone has no 'get all'). Cached until the next write."""
    if ns in _corpus_cache: return _corpus_cache[ns]
    ids = _list_ids(ns); texts, metas = [], []
    if any(not isinstance(vector_id, str) for vector_id in ids):
        raise TypeError("Pinecone corpus contains a non-string vector ID; refusing to call fetch().")
    got = {}
    for b in range(0, len(ids), 100):
        res = _index().fetch(ids=ids[b:b + 100], namespace=ns)
        for vid, v in res.vectors.items(): got[vid] = dict(v.metadata or {})
    ids = [i for i in ids if i in got]
    for i in ids:
        m = got[i]; texts.append(m.pop("text", "")); metas.append(m)
    if ids:                                   # an empty result is never cached - it may only be Pinecone lag
        _corpus_cache[ns] = (ids, texts, metas)
    return ids, texts, metas

def _match(meta, flt):
    """Tiny evaluator for the Pinecone-style filters used here ($and, $eq, $in) so BM25 applies the same filter locally."""
    if not flt: return True
    for k, cond in flt.items():
        if k == "$and":
            if not all(_match(meta, c) for c in cond): return False
        elif isinstance(cond, dict):
            if "$eq" in cond and meta.get(k) != cond["$eq"]: return False
            if "$in" in cond and meta.get(k) not in cond["$in"]: return False
        elif meta.get(k) != cond: return False
    return True

def patient_texts(pid):
    """Lower-cased text of every chunk stored for a patient (used by evaluation.py)."""
    return [t.lower() for t in _corpus(_ns_patient(pid))[1]]

def embed(texts, query=False):
    texts = [QPREFIX + t for t in texts] if query else texts
    return _embedder().encode(texts, normalize_embeddings=True, batch_size=32).tolist()

def tok(t): return re.findall(r"[a-z0-9]+", (t or "").lower())

def expand(q):
    words = tok(q)
    extra = [ABBREV[w] for w in words if w in ABBREV]
    return (q + " " + " ".join(extra)).strip()

def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Prefer paragraph/sentence boundaries; overlap whole trailing sentences, not arbitrary word fragments."""
    text = re.sub(r"[ \t]+", " ", (text or "")).replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    sentences = []
    for para in paragraphs or [text]:
        sentences.extend(x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", para) if x.strip())
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current)) + len(sentence) + 1 > size:
            chunks.append(" ".join(current))
            tail, used = [], 0
            for old in reversed(current):
                if used + len(old) > overlap: break
                tail.insert(0, old); used += len(old)
            current = tail
        current.append(sentence)
    if current: chunks.append(" ".join(current))
    # Avoid a giant single sentence silently exceeding the target; retain it intact for medical units/instructions.
    return list(dict.fromkeys(c for c in chunks if c.strip()))

def index_document(patient_id, doc_id, source, doc_date, doc_type, raw_text, facts):
    hdr = f"[{doc_type or 'other'} | {doc_date or ''} | {source}] "
    items = [(hdr+c, "text") for c in chunk_text(raw_text)] + [(hdr+f, "fact") for f in facts if f]
    if not items: return
    ids = [f"d{doc_id}-{kind}-{i}" for i, (_,kind) in enumerate(items)]
    docs = [d for d,_ in items]
    metas = [{"patient_id":int(patient_id), "doc_id":int(doc_id), "source":source or "", "doc_date":doc_date or "", "doc_type":(doc_type or "other").lower(), "kind":kind} for _,kind in items]
    _upsert(_ns_patient(patient_id), ids, docs, embed(docs), metas)

def delete_document(doc_id, patient_id=None):
    """Delete every chunk of a document. IDs look like d<doc_id>-<kind>-<n>, so the 'd<doc_id>-' prefix selects them."""
    if patient_id is None:
        import database as db
        r = db.q("SELECT patient_id FROM documents WHERE id=?", (int(doc_id),))
        patient_id = r[0]["patient_id"] if r else None
    spaces = [_ns_patient(patient_id)] if patient_id is not None else [n for n in _index().describe_index_stats().namespaces if n.startswith("patient-")]
    for ns in spaces:
        ids = _list_ids(ns, prefix=f"d{int(doc_id)}-")
        for b in range(0, len(ids), 500): _index().delete(ids=ids[b:b + 500], namespace=ns)
        _corpus_cache.pop(ns, None)

def index_kb():
    kb = json.loads((config.KB_DIR/"guidelines.json").read_text(encoding="utf-8"))
    ids, docs, metas = [], [], []
    for key,g in kb.items():
        syn = ", ".join(g.get("synonyms", []))
        def add(aspect, body):
            if body:
                ids.append(f"kb-{key}-{aspect}"); docs.append(f"General guidance for {g['label']} ({syn}) - {aspect}: {body}")
                metas.append({"key":key,"aspect":aspect,"source":"General guideline"})
        add("diet", " | ".join(f"{m}: {'; '.join(v)}" for m,v in g.get("diet",{}).items()))
        add("foods to avoid", "; ".join(g.get("avoid",[])))
        add("physical activity", "; ".join(f"{a['title']} ({a['detail']})" for a in g.get("activity",[])))
        add("self-monitoring", "; ".join(f"{a['title']} ({a['detail']})" for a in g.get("monitoring",[])))
        add("notes",g.get("notes",""))
    if ids: _upsert(KB_NS, ids, docs, embed(docs), metas)

_bm25_cache = {}
def _bm25(ns, flt):
    from rank_bm25 import BM25Okapi
    ids, texts, metas = _corpus(ns)
    keep = [j for j in range(len(ids)) if _match(metas[j], flt)]
    data = {"ids":[ids[j] for j in keep], "documents":[texts[j] for j in keep], "metadatas":[metas[j] for j in keep]}
    key = (ns, hashlib.md5("".join(sorted(data["ids"])).encode()).hexdigest())
    if key not in _bm25_cache:
        _bm25_cache[key] = (BM25Okapi([tok(d) for d in data["documents"]]), data) if data["ids"] else (None, data)
    return _bm25_cache[key]

def _similar(a,b):
    # token-set Jaccard catches exact overlap; containment catches short fact chunks repeated in long chunks.
    aa,bb=set(tok(a)),set(tok(b))
    return len(aa&bb)/max(1,len(aa|bb))

def _search_once(ns, query, flt, queries, top_n, mode, min_score):
    lists=[]; pool={}
    def keep(i,d,m): pool.setdefault(i,{"id":i,"text":d,"meta":m,"score":0.0})
    if mode in ("dense","hybrid","hybrid_rerank"):
        for vec in embed(queries,query=True):
            res=_index().query(vector=vec,top_k=config.DENSE_K,filter=flt,namespace=ns,include_metadata=True)
            ids=[]
            for mt in res.matches:
                m=dict(mt.metadata or {}); d=m.pop("text","")
                ids.append(mt.id); keep(mt.id,d,m)
            lists.append(ids)
    if mode in ("bm25","hybrid","hybrid_rerank"):
        bm,data=_bm25(ns,flt)
        if bm is not None:
            for q in queries:
                scores=bm.get_scores(tok(expand(q)))
                order=[j for j in np.argsort(scores)[::-1][:config.BM25_K] if scores[j]>0]
                ids=[data["ids"][j] for j in order]; lists.append(ids)
                for j in order: keep(data["ids"][j],data["documents"][j],data["metadatas"][j])
    fused={}
    for lst in lists:
        for rank,i in enumerate(lst): fused[i]=fused.get(i,0.0)+1.0/(config.RRF_K+rank+1)
    candidates=sorted(fused,key=fused.get,reverse=True)[:config.RERANK_POOL]
    if not candidates: return []
    if mode=="hybrid_rerank":
        scores=_reranker().predict([(query,pool[i]["text"]) for i in candidates], batch_size=16, show_progress_bar=False)
        for i,score in zip(candidates,scores): pool[i]["score"]=float(score)
        ranked=sorted(candidates,key=lambda i:pool[i]["score"],reverse=True)
        ranked=[i for i in ranked if pool[i]["score"]>=min_score]
    else:
        for i in candidates: pool[i]["score"]=fused[i]
        ranked=candidates
    out=[]
    for i in ranked:
        if all(_similar(pool[i]["text"],o["text"])<0.82 for o in out):
            out.append(pool[i])
        if len(out)>=top_n: break
    return out

def _search(ns, query, flt, extra, top_n, mode, min_score):
    qs=list(dict.fromkeys([expand(query)]+[expand(x) for x in (extra or []) if x and x!=query]))
    return _search_once(ns,query,flt,qs,top_n,mode,min_score)

def search_patient(query, patient_id, extra=None, top_n=config.TOP_N, mode="hybrid_rerank", min_score=None):
    """Patient-isolated search (own namespace + patient_id filter). Apply doc-type filter only for clear intents; fall back unfiltered if no results."""
    score=config.MIN_RERANK_SCORE if min_score is None else min_score
    ns=_ns_patient(patient_id)
    base={"patient_id":{"$eq":int(patient_id)}}
    intent=classify_query(query)
    if intent:
        types=[intent, "discharge_summary"] if intent=="prescription" else [intent]
        found=_search(ns,query,{"$and":[base,{"doc_type":{"$in":types}}]},extra,top_n,mode,score)
        if found: return found
    return _search(ns,query,base,extra,top_n,mode,score)

def search_kb(query, extra=None, top_n=3, mode="hybrid_rerank"):
    return _search(KB_NS,query,None,extra,top_n,mode,config.MIN_RERANK_SCORE)


def index_stats():
    """{namespace: vector_count} for the whole index."""
    st = _index().describe_index_stats()
    out = {}
    for name, v in dict(getattr(st, "namespaces", None) or {}).items():
        n = v.get("vector_count") if isinstance(v, dict) else getattr(v, "vector_count", 0)
        out[name] = int(n or 0)
    return out


def index_health(pid):
    """{documents, vectors, ok, error}: ok=False means documents exist in SQLite but Pinecone has no vectors for this patient."""
    import database as db
    out = {"documents": db.q("SELECT COUNT(*) AS n FROM documents WHERE patient_id=?", (int(pid),))[0]["n"], "vectors": 0, "ok": True, "error": ""}
    if not out["documents"]:
        return out
    try:
        out["vectors"] = len(_list_ids(_ns_patient(pid)))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["ok"] = out["vectors"] > 0
    return out


def empty_index_message(pid, h):
    return (f"Pinecone holds {h['vectors']} vectors for patient {pid}, but {h['documents']} document(s) are stored in the app database"
            f"{' (' + h['error'] + ')' if h['error'] else ''}. The retriever has nothing to search, which is why every retrieval score is 0. "
            f"Re-index your records (button in the app, or: python -c \"import retriever; print(retriever.reindex_patient({pid}))\").")


def _facts_for(pid, did):
    import database as db
    facts = []
    for m in db.q("SELECT * FROM medications WHERE patient_id=? AND doc_id=?", (pid, did)):
        facts.append(f"Medication: {m.get('name')} {m.get('strength') or ''}; dose {m.get('dose') or ''}; frequency {m.get('frequency') or ''}; scheduled times {m.get('times') or ''}; {m.get('meal_relation') or ''}; instructions {m.get('instructions') or ''}")
    for lab in db.q("SELECT * FROM labs WHERE patient_id=? AND doc_id=?", (pid, did)):
        val = lab.get('value') if lab.get('value') is not None else lab.get('value_text')
        facts.append(f"Lab result ({lab.get('date')}): {lab.get('test')} = {val} {lab.get('unit') or ''}; reference {lab.get('ref_low')}-{lab.get('ref_high')}; flag {lab.get('flag') or ''}")
    for cond in db.q("SELECT * FROM conditions WHERE patient_id=? AND doc_id=?", (pid, did)):
        facts.append(f"Diagnosis: {cond.get('name')}")
    return facts


def _index_patient_docs(pid):
    import database as db
    docs = db.q("SELECT * FROM documents WHERE patient_id=? ORDER BY id", (int(pid),))
    for doc in docs:
        did = int(doc["id"])
        index_document(int(pid), did, doc.get("filename") or "uploaded document", doc.get("doc_date") or "", doc.get("doc_type") or "other",
                       doc.get("raw_text") or "", _facts_for(int(pid), did))
    return len(docs)


def reindex_patient(pid):
    """Re-embed ONE patient's stored documents into Pinecone (fast fix when the index is empty or out of date). Returns the document count."""
    pid = int(pid)
    try:
        _index().delete(delete_all=True, namespace=_ns_patient(pid))
    except Exception:
        pass                                                   # the namespace may not exist yet
    _corpus_cache.pop(_ns_patient(pid), None)
    n = _index_patient_docs(pid)
    if index_stats().get(KB_NS, 0) == 0:
        index_kb()
    return n


def rebuild_all_indexes():
    """Re-embed every stored patient document and the knowledge base after changing models/chunk settings."""
    import database as db
    idx = _index()
    for ns in list(idx.describe_index_stats().namespaces):
        try: idx.delete(delete_all=True, namespace=ns)
        except Exception: pass
    _corpus_cache.clear(); _bm25_cache.clear()
    total = 0
    for r in db.q("SELECT DISTINCT patient_id FROM documents ORDER BY patient_id"):
        total += _index_patient_docs(r["patient_id"])
    index_kb()
    return total
