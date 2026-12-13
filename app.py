import json
from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st
from datetime import timedelta
import auth, config, database as db, evaluation, extraction, foods, guardrails as gr, ingestion, make_eval_set, patient_history, planner, rag, reminders, retriever, viz

st.set_page_config(page_title="MediGuide-HybridRAG", page_icon="💊", layout="wide")
db.init()


@st.cache_resource
def boot():
    retriever.index_kb()
    reminders.start()
    return True


boot()
# NB: no full-page auto-refresh - it restarted the script every 30 s and cut off chat answers that were still being generated.
# Only the "Due now" list and the timetable status refresh themselves, as fragments.


# ---------------- login ----------------
def login_screen():
    st.title("💊 MediGuide-HybridRAG")
    t_in, t_new = st.tabs(["Log in", "Create account"])
    with t_in:
        with st.form("login"):
            u = st.text_input("Username"); p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                user, err = auth.login(u, p)
                if user: st.session_state["user"] = user; st.rerun()
                st.error(err)
    with t_new:
        free = auth.unclaimed_patients()
        with st.form("signup"):
            u = st.text_input("Choose a username"); p = st.text_input("Choose a password (8+ characters)", type="password")
            p2 = st.text_input("Repeat password", type="password")
            link, details = None, {}
            opts = {"Create a new patient record": None, **{f"{x['name']} (existing record #{x['id']})": x["id"] for x in free}}
            if free: link = opts[st.selectbox("Patient record", list(opts), help="Records made before logins existed can be linked to an account.")]
            if not link:
                details = dict(name=st.text_input("Patient name"), age=st.number_input("Age", 0, 120, 40), sex=st.selectbox("Sex", ["F", "M", "Other"]),
                               allergies=st.text_input("Known allergies (comma separated)"))
            if st.form_submit_button("Create account", type="primary"):
                if p != p2: st.error("Passwords don't match.")
                else:
                    user, err = auth.register(u, p, details, link)
                    if user: st.session_state["user"] = user; st.rerun()
                    st.error(err)


user = st.session_state.get("user")
if not user:
    login_screen(); st.stop()

# ---------------- sidebar ----------------
st.sidebar.title("💊 MediGuide-HybridRAG")
st.sidebar.caption(f"Signed in as **{user['username']}**")
if st.sidebar.button("Log out"):
    st.session_state.clear(); st.rerun()
pid = user["patient_id"]                          # an account only ever sees its own record
_p = db.q("SELECT * FROM patients WHERE id=?", (pid,))
if not _p:
    st.error("This account has no patient record."); st.stop()
pat = _p[0]
reminders.catch_up(pid)                           # items whose time has passed get a record automatically (Pending, then Missed)
st.sidebar.markdown(f"**Patient:** {pat['name']}")
if f"idx_ok_{pid}" not in st.session_state or not st.session_state[f"idx_ok_{pid}"]:          # one Pinecone call per session while healthy
    try: st.session_state[f"idx_ok_{pid}"] = (_h := retriever.index_health(pid))["ok"]
    except Exception as _e: _h, st.session_state[f"idx_ok_{pid}"] = {"documents": 0, "vectors": 0, "ok": False, "error": str(_e)}, False
    if not st.session_state[f"idx_ok_{pid}"]:
        st.warning(f"⚠️ Pinecone has {_h['vectors']} vectors for your {_h['documents']} stored document(s)"
                   f"{' - ' + _h['error'] if _h['error'] else ''}. Search and evaluation return nothing (all scores 0) until your records are re-indexed.")
        if st.button("🔄 Re-index my records into Pinecone", type="primary", key="reindex_btn"):
            with st.spinner("Embedding your documents..."):
                st.toast(f"Re-indexed {retriever.reindex_patient(pid)} document(s)", icon="✅")
            st.session_state.pop(f"idx_ok_{pid}", None); st.rerun()
st.sidebar.caption("Informational tool - not a substitute for medical advice.")
if not config.OPENAI_API_KEY:
    st.sidebar.warning("OPENAI_API_KEY missing: chatbot & scanned-document reading disabled.")

t_up, t_chat, t_plan, t_dash, t_doc, t_eval = st.tabs(["📤 Upload & verify", "💬 Chatbot", "📅 Timetable", "📊 Dashboard", "📜 Patient history", "📏 Evaluation"])

# ---------------- upload ----------------
with t_up:
    files = st.file_uploader("Prescriptions / lab reports (PDF, image, DOCX, TXT)", accept_multiple_files=True,
                             type=["pdf", "png", "jpg", "jpeg", "webp", "docx", "txt"])
    dd = st.date_input("Document date (optional - overrides detected date)", value=None)
    if st.button("Extract & index", type="primary") and files:
        for f in files:
            with st.spinner(f"Reading {f.name} ..."):
                try:
                    r = ingestion.ingest(pid, f.name, f.getvalue(), dd.isoformat() if dd else None)
                    if r.get("duplicate"):
                        st.info(f"{f.name}: already uploaded for this patient - skipped."); continue
                    st.success(f"{f.name}: {len(r['extraction'].get('medications') or [])} medicines, "
                               f"{len(r['extraction'].get('labs') or [])} lab values, {len(r['extraction'].get('diagnoses') or [])} diagnoses")
                    for w in r["warnings"]:
                        st.warning(w)
                except Exception as e:
                    st.error(f"{f.name}: {e}")
    st.subheader("Medicines - review against the original prescription")
    meds = db.rows("medications", patient_id=pid)
    if meds:
        cols = ["id", "name", "strength", "dose", "frequency", "times", "meal_relation", "duration_days", "end_date", "active", "flags"]
        df = pd.DataFrame(meds)[cols]; df["active"] = df["active"].astype(bool)
        ed = st.data_editor(df, disabled=["id", "flags"], hide_index=True, use_container_width=True, key="meds_ed")
        st.caption("`times` = HH:MM comma-separated (leave blank to recompute from frequency).")
        if st.button("✅ Confirm medicines are correct"):
            def _clean(v):                                   # empty cells in the editor arrive as NaN / None
                return "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
            for _, r in ed.iterrows():
                freq, meal = _clean(r["frequency"]), _clean(r["meal_relation"])
                times = _clean(r["times"]) or ",".join(extraction.resolve_times(freq, freq, meal)[0])
                dur = pd.to_numeric(r["duration_days"], errors="coerce")
                db.update("medications", int(r["id"]), name=_clean(r["name"]), strength=_clean(r["strength"]), dose=_clean(r["dose"]),
                          frequency=freq, times=times, meal_relation=meal, duration_days=None if dur != dur else int(dur),
                          end_date=_clean(r["end_date"]) or None, active=int(bool(r["active"])), verified=1)
            st.success("Saved & verified."); st.rerun()
    for w in gr.interaction_warnings([m["name"] for m in db.active_meds(pid)], pat["allergies"]):
        st.error(w)
    with st.expander("📁 My files", expanded=True):
        docs = db.rows("documents", patient_id=pid, order="doc_date DESC")
        if not docs: st.caption("No files uploaded yet.")
        for d in docs:
            c1, c3, c4, c2 = st.columns([5, 2, 1, 1]); c1.write(f"**{d['filename']}** - {d['doc_type']} - {d['doc_date']}\n\n{d['summary'] or ''}")
            sp = d.get("stored_path")
            if sp and Path(sp).exists(): c4.download_button("⬇", Path(sp).read_bytes(), d["filename"], key=f"dl{d['id']}", help="Download the original file")
            nd = c3.date_input("Document date", value=date.fromisoformat(d["doc_date"]), key=f"dd{d['id']}")
            if nd.isoformat() != d["doc_date"]:
                db.redate_document(d["id"], nd.isoformat()); st.rerun()
            if c2.button("🗑", key=f"del{d['id']}"):
                retriever.delete_document(d["id"])
                for t in ("medications", "conditions", "labs", "vitals", "documents"):
                    db.x(f"DELETE FROM {t} WHERE {'id' if t == 'documents' else 'doc_id'}=?", (d["id"],))
                st.rerun()

# ---------------- chatbot ----------------
with t_chat:
    hist = db.q("SELECT role, content, sources FROM chat WHERE patient_id=? ORDER BY id DESC LIMIT 20", (pid,))[::-1]
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["sources"]:
                with st.expander("Sources"):
                    for k, v in json.loads(m["sources"]).items(): st.caption(f"**{k}** {v}")
    if q := st.chat_input("Ask about your medicines, reports, diet or schedule..."):
        st.chat_message("user").markdown(q)
        with st.chat_message("assistant"), st.spinner("Searching your records..."):
            res = None
            try:
                res = rag.answer(pid, q, hist)
            except Exception as e:
                st.error(f"Chat request failed: {type(e).__name__}: {e}")
                st.caption(
                    "If the error mentions Pinecone, confirm that the corrected retriever.py from this ZIP "
                    "replaced the old file. If it mentions OpenAI, check the project's .env file, API key, "
                    "internet connection, and API billing/quota. The first search may also download models."
                )
                st.exception(e)
            if res:
                st.markdown(res["answer"])
                if not res.get("blocked"):
                    st.caption(f"confidence: {res.get('confidence')} · faithfulness: {res.get('faithfulness'):.2f}" if res.get("faithfulness") is not None else "")
                    with st.expander("Sources"):
                        for k, v in res["sources"].items(): st.caption(f"**{k}** {v}")

# ---------------- timetable ----------------
ICONS = {"medicine": "💊", "diet": "🥗", "activity": "🏃", "monitoring": "📈", "hydration": "💧"}


def timetable_list(plan):
    """Today's timetable with a live status per item (Completed / Pending / Upcoming / Missed / Skipped)."""
    stat = reminders.today_status(pid, plan["items"])
    keys = [k for k, _ in stat]
    m = st.columns(5)
    for col, (k, lab) in zip(m, (("taken", "✅ Completed"), ("pending", "⏳ Pending"), ("upcoming", "🕒 Upcoming"), ("missed", "❌ Missed"), ("skipped", "⏭ Skipped"))):
        col.metric(lab, keys.count(k))
    for idx, (it, (sk, nid)) in enumerate(zip(plan["items"], stat)):
        c1, c2, c3 = st.columns([6, 2, 1])
        c1.markdown(f"**{it['time']}** {ICONS[it['category']]} **{it['title']}** - {it['detail']}  \n<sub>{it['source']}</sub>", unsafe_allow_html=True)
        c2.markdown(reminders.STATUS_LABEL[sk])
        if sk in ("pending", "missed"):
            if c3.button("✔ Done", key=f"tt{idx}_{nid}"): reminders.mark(nid, "taken"); st.rerun()
        elif sk == "unrecorded":
            if c3.button("✔ Done", key=f"tu{idx}_{it['time']}_{it['title']}"):
                reminders.set_state(pid, date.today().isoformat(), it["title"], it["time"], it["category"], True); st.rerun()


with t_plan:
    refine = st.checkbox("AI-personalise diet/activity using my labs (suggestions only)")
    pkey = f"plan_{pid}"                                   # per patient, so switching patient never shows someone else's plan
    if st.button("Generate timetable", type="primary"):
        st.session_state[pkey] = planner.build_timetable(pid, refine)
    if pkey not in st.session_state:                       # visible right after login, built from this patient's own records
        try: st.session_state[pkey] = planner.build_timetable(pid, False)
        except Exception: pass
    plan = st.session_state.get(pkey)
    if plan:
        for w in plan["warnings"]: st.warning(w)
        st.caption("Based on: " + ("; ".join(f"**{k}** ({v})" for k, v in plan["matched"].items()) or "no matching conditions found"))
        st.fragment(run_every=15)(timetable_list)(plan)
        st.caption("Status updates by itself when you mark each task Completed or Skip. Turn on **Activate reminders** below so doses are tracked.")
        if plan["as_needed"]: st.info("As needed (SOS): " + " · ".join(plan["as_needed"]))
        if plan["avoid"]: st.error("Limit / avoid: " + "; ".join(plan["avoid"]))
        if plan["items"]:
            st.plotly_chart(viz.daily_schedule(plan["items"]), use_container_width=True, key="chart_schedule")
            c1, c2, c3 = st.columns(3)
            if c1.button("⏰ Activate reminders"): reminders.sync(pid, plan["items"]); st.success("Reminders scheduled.")
            c2.download_button("📆 Calendar (.ics)", reminders.export_ics(pid, plan["items"]), "mediguide.ics", "text/calendar")
            c3.download_button("⬇ CSV", pd.DataFrame(plan["items"]).to_csv(index=False), "timetable.csv")

    if plan and plan.get("foods"):
        st.divider()
        st.subheader("🥗 Uses of the foods in your diet plan")
        st.caption("Why each food on your plan is suggested. General nutrition information - not medical treatment.")
        imgs = foods.images([f["wiki"] for f in plan["foods"]])
        for i in range(0, len(plan["foods"]), 3):
            for col, f in zip(st.columns(3), plan["foods"][i:i + 3]):
                with col:
                    url = imgs.get(f["wiki"])
                    if url: st.image(url, width=220)
                    else: st.markdown(f"<div style='font-size:72px;line-height:1.1'>{f['emoji']}</div>", unsafe_allow_html=True)
                    st.markdown(f"**{f['emoji']} {f['name']}**")
                    st.write(f["uses"])
                    if f["for_"]: st.caption("On your plan for: " + ", ".join(f["for_"]))
        st.caption("Photos: Wikipedia / Wikimedia Commons, loaded from the internet (an icon is shown if a photo can't be loaded).")

# ---------------- dashboard ----------------
with t_dash:
    meds, conds = db.active_meds(pid), db.rows("conditions", patient_id=pid)
    c = st.columns(4); c[0].metric("Active medicines", len(meds)); c[1].metric("Conditions", len({x['name'] for x in conds}))
    c[2].metric("Documents", len(db.rows("documents", patient_id=pid))); _s = patient_history.adherence_summary(pid, 30); c[3].metric("Timetable followed (30d)", f"{_s['followed_pct']}%" if _s["followed_pct"] is not None else "-")
    st.write("**Conditions:** " + (", ".join(dict.fromkeys(x["name"] for x in conds)) or "none recorded"))
    labs = db.rows("labs", patient_id=pid, order="date")
    tests = sorted({l["test"] for l in labs if l["value"] is not None})
    if tests:
        st.plotly_chart(viz.lab_trend(labs, st.selectbox("Lab test", tests, key="dash_lab_pick")), use_container_width=True, key="chart_lab")
    with st.expander("➕ Log vitals"):
        v = st.columns(6); vals = [v[i].number_input(l, 0.0, 400.0, 0.0, key=f"v{l}") for i, l in enumerate(["Systolic", "Diastolic", "Glucose", "Weight", "Pulse", "SpO2"])]
        if st.button("Save vitals"):
            db.insert("vitals", patient_id=pid, date=date.today().isoformat(), systolic=vals[0] or None, diastolic=vals[1] or None,
                      glucose=vals[2] or None, weight=vals[3] or None, heart_rate=vals[4] or None, spo2=vals[5] or None); st.rerun()
    vit = db.rows("vitals", patient_id=pid, order="date")
    if vit: st.plotly_chart(viz.vitals_chart(vit), use_container_width=True, key="chart_vitals")
    st.plotly_chart(viz.med_timeline(db.rows("medications", patient_id=pid)), use_container_width=True, key="chart_meds")

# ---------------- patient history ----------------
with t_doc:
    st.caption("A read-only record of how the timetable was followed on previous days. You can show this screen to your doctor at a visit.")
    days = st.slider("Days to show", 7, 90, 14, key="hist_days")
    rows = reminders.log_rows(pid, days)
    if not rows:
        st.info("No timetable has been tracked yet. Open **Timetable -> Generate timetable -> ⏰ Activate reminders**, then tick items off "
                "as you do them (in the Timetable tab).")
    else:
        k = patient_history.kpis(rows)
        dash = lambda v: f"{v}%" if v is not None else "-"
        m = st.columns(5)
        m[0].metric("Timetable followed", dash(k["followed_pct"])); m[1].metric("Medicines taken", dash(k["medicine_pct"]))
        m[2].metric("Days fully followed", f"{k['full_days']} / {k['days_tracked']}"); m[3].metric("Missed / skipped", f"{k['missed']} / {k['skipped']}")
        m[4].metric("Tracking coverage", dash(k["coverage_pct"]), help="Share of scheduled items that have a recorded outcome. Low coverage means the app was closed or items were not ticked.")
        st.plotly_chart(viz.follow_daily(rows), use_container_width=True, key="hist_daily")
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.follow_by_category(rows), use_container_width=True, key="hist_cat")
        c2.plotly_chart(viz.follow_by_period(rows), use_container_width=True, key="hist_period")
        kinds = sorted({r["category"] for r in rows})
        pick = st.multiselect("Show in the day-by-day grid", kinds, default=kinds, format_func=lambda c: f"{ICONS.get(c, '')} {c}", key="hist_kinds")
        st.plotly_chart(viz.follow_grid([r for r in rows if r["category"] in pick]), use_container_width=True, key="hist_grid")
        st.caption("Grey = no outcome recorded (the app was closed, or the item was never ticked). It is not counted as missed - "
                   "fill it in below if you did follow the plan.")
    with st.expander("✍️ Fill in or correct a past day"):
        fd = st.date_input("Day", value=date.today() - timedelta(days=1), min_value=date.today() - timedelta(days=90), max_value=date.today(), key="fill_day")
        day_rows = [r for r in reminders.log_rows(pid, 90) if r["day"] == fd.isoformat()]
        if not day_rows:
            st.caption("Nothing was scheduled on that day (reminders were not active yet).")
        else:
            picks = {(r["time"], r["label"], r["category"]): st.checkbox(f"{r['time']} {ICONS.get(r['category'], '')} {r['label']}", value=(r["state"] == "taken"),
                                                                         key=f"fill_{fd}_{i}_{r['time']}_{r['label']}") for i, r in enumerate(day_rows)}
            st.caption("Tick what you actually did; unticked items are saved as missed.")
            if st.button("Save this day"):
                for (t, lab, cat), done in picks.items(): reminders.set_state(pid, fd.isoformat(), lab, t, cat, done)
                st.success("Saved."); st.rerun()
    vit = db.rows("vitals", patient_id=pid, order="date")
    if vit:
        st.subheader("Vitals"); st.plotly_chart(viz.vitals_chart(vit), use_container_width=True, key="hist_vitals")
    h_labs = db.rows("labs", patient_id=pid, order="date")
    h_tests = sorted({l["test"] for l in h_labs if l["value"] is not None})
    if h_tests:
        st.subheader("Lab results"); st.plotly_chart(viz.lab_trend(h_labs, st.selectbox("Lab test", h_tests, key="hist_lab_pick")), use_container_width=True, key="hist_lab")
    st.subheader("Records timeline")
    st.dataframe(pd.DataFrame(patient_history.timeline(pid, days), columns=["Date", "Type", "Detail"]), use_container_width=True, hide_index=True)
    if rows:
        st.subheader("Day-by-day log")
        hdf = pd.DataFrame(patient_history.daily_history(rows))
        sel = st.multiselect("Status", sorted(hdf["Status"].unique()), default=sorted(hdf["Status"].unique()), key="hist_status")
        hdf = hdf[hdf["Status"].isin(sel)]
        st.dataframe(hdf, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download log (CSV)", hdf.to_csv(index=False), "timetable_history.csv")
    q = st.text_input("🔎 Search my records (e.g. 'HbA1c trend', 'last prescription')")
    if q:
        for h in patient_history.search_history(pid, q): st.markdown(f"**{h['date']}** · {h['source']}  \n{h['text']}")
    if st.button("Generate history summary"):
        with st.spinner("Summarising..."): st.session_state[f"sum_{pid}"] = patient_history.history_summary(pid, days)
    if st.session_state.get(f"sum_{pid}"):
        st.markdown(st.session_state[f"sum_{pid}"]); st.download_button("⬇ Download summary", st.session_state[f"sum_{pid}"], "history_summary.md")


# ---------------- evaluation: retriever + generator scores on this patient's own records ----------------
with t_eval:
    st.caption("Measures retrieval and answer quality on your uploaded records. For reliable precision scores, use manually checked relevant passage labels in eval_set.json. Nothing here is written to your chat.")
    src = st.radio("Test questions", ["Build from my records", "Upload an eval_set.json"], horizontal=True, key="ev_src")
    up = st.file_uploader("eval_set.json", type=["json"], key="ev_file") if src.startswith("Upload") else None
    gen_on = st.checkbox("Also score the answer generator (calls OpenAI - takes a few minutes)", value=True, key="ev_gen")
    if st.button("▶ Run evaluation", type="primary", key="ev_run"):
        try:
            if not db.rows("documents", patient_id=pid):
                st.error("Upload a prescription or report first - the scores are measured on your own records.")
            else:
                if src.startswith("Upload"):
                    data = json.load(up) if up else []
                    for d in data: d["patient_id"] = pid                       # an account can only evaluate its own record
                else:
                    data = make_eval_set.build(pid)
                if not evaluation.prepare(data):
                    st.error("No usable questions. Add a manually verified `relevant` list to each eval_set.json question, or upload records and use Build from my records.")
                else:
                    bar = st.progress(0.0, text="Starting...")
                    st.session_state[f"eval_{pid}"] = evaluation.compute(data, gen_on, progress=lambda f, m: bar.progress(f, text=m))
                    bar.empty()
        except retriever.IndexEmptyError as e:
            st.error(str(e))
            st.session_state.pop(f"idx_ok_{pid}", None)
        except Exception as e:
            st.error(f"Evaluation failed: {e}")
    res = st.session_state.get(f"eval_{pid}")
    if res:
        st.subheader("🔎 Retriever")
        st.caption(f"{res['n_scored']} questions. Precision@3 = relevant passages in the top 3 divided by 3 (missing results count as irrelevant); Recall@3 = share of labelled facts found in the top 3; "
                   "MRR / nDCG = how high the relevant passages rank; Answer relevance = how close the retrieved passages are, in meaning, to the wanted answer (the reference answer, or the question if none).")
        rdf = pd.DataFrame(res["retrieval"]).rename(columns={"name": "Method"}).drop(columns="mode")
        st.dataframe(rdf.style.format({c: "{:.3f}" for c in rdf.columns if c != "Method"}), use_container_width=True, hide_index=True)
        st.plotly_chart(viz.eval_retrieval_chart(res["retrieval"]), use_container_width=True, key="ev_ret_chart")
        st.metric("Abstention on unrelated questions", f"{res['abstention']:.0%}", help="Share of off-topic questions (e.g. 'capital of France') for which nothing is retrieved, so the bot has nothing to answer from. 100% is best.")
        if res["generation"]:
            g = res["generation"]
            st.subheader("✍️ Generator")
            m = st.columns(4)
            m[0].metric("Faithfulness", f"{g['faithfulness']:.2f}", help="Share of claims in the answers that the retrieved records support (judged claim by claim by the model).")
            m[1].metric("Answer relevance", f"{g['answer_relevance']:.2f}", help="Similarity between the question and the answer.")
            m[2].metric("Answer correctness", "-" if g["correctness"] != g["correctness"] else f"{g['correctness']:.2f}", help="Similarity between the answer and the reference answer.")
            m[3].metric("Answer completeness", "-" if g.get("completeness", float("nan")) != g.get("completeness", float("nan")) else f"{g['completeness']:.2f}",
                        help="Share of the labelled key facts (the `relevant` list) that the answer mentions. 1.00 = nothing left out.")
            st.plotly_chart(viz.eval_generation_chart(g), use_container_width=True, key="ev_gen_chart")
            with st.expander("Per-question results"):
                st.dataframe(pd.DataFrame(g["rows"]), use_container_width=True, hide_index=True)
        elif gen_on:
            st.info("No answers were scored (every question was blocked or no answers came back).")
        st.download_button("⬇ Download results (JSON)", json.dumps(res, indent=2, default=str), "evaluation_results.json", key="ev_dl")
        st.caption("Reading the scores: they come from a small set of questions about one patient, and the faithfulness judge is the same model that wrote the answers. "
                   "Use them to compare methods and spot regressions, not as a certificate of accuracy.")