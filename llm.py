"""Thin OpenAI wrapper (gpt-4o-mini): retries, JSON mode, image / scanned-PDF input."""
import base64, json, re, time
import config

_client = None


def available() -> bool:
    return bool(config.OPENAI_API_KEY)


def _c():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def _img(data: bytes, media_type: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{base64.b64encode(data).decode()}"}}


def media_blocks(data: bytes, media_type: str, max_pages: int = 6) -> list:
    """Images pass through; scanned PDFs are rasterised page by page (PyMuPDF) so the vision model can read them."""
    if media_type == "application/pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise RuntimeError("Install PyMuPDF to read scanned PDFs:  pip install pymupdf")
        doc = fitz.open(stream=data, filetype="pdf")
        return [_img(p.get_pixmap(dpi=130).tobytes("png"), "image/png") for p in list(doc)[:max_pages]]
    return [_img(data, media_type)]


def complete(system: str, content, max_tokens: int = 2000, json_mode: bool = False) -> str:
    import openai
    msgs = content if isinstance(content, list) and content and isinstance(content[0], dict) \
        and "role" in content[0] else [{"role": "user", "content": content}]
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    transient = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError, openai.APITimeoutError)
    last = None
    for attempt in range(3):
        try:
            r = _c().chat.completions.create(model=config.LLM_MODEL, temperature=0, max_tokens=max_tokens,
                                             messages=[{"role": "system", "content": system}] + msgs, **kw)
            return r.choices[0].message.content or ""
        except transient as e:            # only transient errors are retried; real errors surface immediately
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM call failed after retries: {last}")


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("no JSON object in model output")
    return json.loads(text[s:e + 1])


def complete_json(system: str, content, max_tokens: int = 3000) -> dict:
    return parse_json(complete(system + "\nReturn ONLY one valid JSON object, no prose.", content, max_tokens, json_mode=True))
