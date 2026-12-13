"""Food knowledge for the timetable: which foods the diet plan mentions, what they are good for (uses), and a picture"""
import json, re, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import config

FOODS = json.loads((config.KB_DIR / "foods.json").read_text(encoding="utf-8"))
_img = {}                      # title -> (url | None, fetched_at)
_FAIL_TTL = 600                # retry a failed picture after 10 minutes (e.g. when offline)


def match_foods(texts):
    """Foods mentioned in the given diet texts, in order of first appearance."""
    blob = " | ".join(texts).lower()
    hits = []
    for f in FOODS:
        pos = [m.start() for k in f["keywords"] for m in [re.search(rf"\b{re.escape(k)}", blob)] if m]
        if pos:
            hits.append((min(pos), f))
    return [f for _, f in sorted(hits, key=lambda x: x[0])]


def _fetch(title):
    url = None
    try:
        import requests
        r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_")),
                         headers={"User-Agent": "MediGuide/1.0 (educational project)"}, timeout=6)
        if r.ok:
            url = (r.json().get("thumbnail") or {}).get("source")
    except Exception:
        pass
    _img[title] = (url, time.time())
    return url


def images(titles):
    """{wiki_title: image_url or None}, fetched in parallel and cached (successes for good, failures for 10 minutes)."""
    todo = [t for t in dict.fromkeys(titles) if t not in _img or (_img[t][0] is None and time.time() - _img[t][1] > _FAIL_TTL)]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_fetch, todo))
    return {t: _img[t][0] for t in titles if t in _img}
