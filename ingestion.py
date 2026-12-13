"""Upload -> read (text / scanned / image) -> extract -> validate -> store -> index."""
import hashlib, io, re, time
import config, database as db, extraction, guardrails as gr, retriever

MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".pdf": "application/pdf"}


def _pdf_text(data):
    import pdfplumber
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)


def _docx_text(data):
    import docx
    return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)


def ingest(pid, filename, data: bytes, doc_date=None) -> dict:
    ext_ = "." + filename.rsplit(".", 1)[-1].lower()
    digest = hashlib.sha256(data).hexdigest()
    if db.q("SELECT id FROM documents WHERE patient_id=? AND content_hash=?", (pid, digest)):
        return {"duplicate": True, "doc_id": None, "extraction": {}, "warnings": []}   # same file already stored
    safe = re.sub(r"[^\w.\-]", "_", filename)
    stored = config.UPLOAD_DIR / f"{pid}_{int(time.time())}_{safe}"
    stored.write_bytes(data)
    text, binary, mt = None, None, None
    if ext_ == ".pdf":
        text = _pdf_text(data)
        if len(text.strip()) < 150:           # scanned PDF -> let the vision model read it
            binary, mt, text = data, "application/pdf", None
    elif ext_ in MEDIA:
        binary, mt = data, MEDIA[ext_]
    elif ext_ == ".docx":
        text = _docx_text(data)
    else:
        text = data.decode("utf-8", errors="ignore")
    ext = extraction.finalize(extraction.extract(text=text, data=binary, media_type=mt), doc_date)
    raw = ext.get("transcription") or text or ""
    pat = ext.get("patient") or {}
    doc_id = db.insert("documents", patient_id=pid, filename=filename, doc_type=ext.get("doc_type") or "other",
                       doc_date=ext["doc_date"], doctor=ext.get("doctor"), summary=ext.get("summary"), raw_text=raw,
                       content_hash=digest, stored_path=str(stored))
    facts, warnings = [], []
    existing = {c["name"].lower() for c in db.rows("conditions", patient_id=pid)}
    for c in ext.get("diagnoses") or []:
        if c.lower() not in existing:
            db.insert("conditions", patient_id=pid, doc_id=doc_id, name=c)
            existing.add(c.lower())
        facts.append(f"Diagnosis: {c}")
    if ext.get("allergies"):
        cur = db.q("SELECT allergies FROM patients WHERE id=?", (pid,))[0]["allergies"] or ""
        merged = ", ".join(dict.fromkeys([a.strip() for a in (cur.split(",") + ext["allergies"]) if a.strip()]))
        db.update("patients", pid, allergies=merged)
    for l in ext.get("labs") or []:
        db.insert("labs", patient_id=pid, doc_id=doc_id, test=l.get("test") or "?", value=l.get("value"),
                  value_text=l.get("value_text"), unit=l.get("unit"), ref_low=l.get("ref_low"),
                  ref_high=l.get("ref_high"), flag=l.get("flag"), date=ext["doc_date"])
        facts.append(f"Lab result ({ext['doc_date']}): {l.get('test')} = {l.get('value') if l.get('value') is not None else l.get('value_text')} "
                     f"{l.get('unit') or ''}; reference {l.get('ref_low')}-{l.get('ref_high')}; flag {l.get('flag')}")
    v = ext.get("vitals") or {}
    if any(v.get(k) for k in v):
        db.insert("vitals", patient_id=pid, doc_id=doc_id, date=ext["doc_date"], **{k: v.get(k) for k in
                  ("systolic", "diastolic", "glucose", "weight", "heart_rate", "spo2", "temp")})
    meds = ext.get("medications") or []
    if meds and ext.get("doc_type") in ("prescription", "discharge_summary"):   # newer prescription supersedes same-drug older ones
        for m in meds:
            for old in db.q("SELECT id FROM medications WHERE patient_id=? AND active=1 AND lower(name)=lower(?)", (pid, m["name"])):
                db.update("medications", old["id"], active=0)
    for m in meds:
        flags = gr.validate_medication(m)
        db.insert("medications", patient_id=pid, doc_id=doc_id, name=m.get("name"), strength=m.get("strength"),
                  form=m.get("form"), dose=m.get("dose"), frequency=m.get("frequency") or m.get("timing_pattern"),
                  times=",".join(m["times"]), meal_relation=m.get("meal_relation"), duration_days=m.get("duration_days"),
                  start_date=m["start_date"], end_date=m["end_date"], instructions=m.get("instructions"), flags="; ".join(flags))
        warnings += [f"{m.get('name')}: {f}" for f in flags]
        facts.append(f"Medication: {m.get('name')} {m.get('strength') or ''} ({m.get('form') or ''}); dose {m.get('dose')}; "
                     f"frequency {m.get('frequency')} ({m.get('timing_pattern')}); scheduled times {', '.join(m['times']) or 'as needed'}; "
                     f"{m.get('meal_relation') or ''}; duration {m.get('duration_days') or 'unspecified'} days; {m.get('instructions') or ''}")
    if ext.get("summary"):
        facts.append(f"Document summary: {ext['summary']}")
    retriever.index_document(pid, doc_id, filename, ext["doc_date"], ext.get("doc_type"), raw, facts)
    if pat.get("age") or pat.get("sex"):
        cur = db.q("SELECT age,sex FROM patients WHERE id=?", (pid,))[0]
        db.update("patients", pid, age=cur["age"] or pat.get("age"), sex=cur["sex"] or pat.get("sex"))
    if ext.get("date_defaulted"):
        warnings.append(f"No date found in {filename}: filed under today ({ext['doc_date']}). "
                        "Set the real date under 'Uploaded documents' so it appears on the right day in history.")
    warnings += gr.interaction_warnings([m["name"] for m in db.active_meds(pid)],
                                        db.q("SELECT allergies FROM patients WHERE id=?", (pid,))[0]["allergies"])
    return {"doc_id": doc_id, "extraction": ext, "warnings": warnings}
