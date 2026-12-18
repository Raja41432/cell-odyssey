# app.py — Cell Odyssey backend (Flask + Groq), runs as one Vercel Function
import os, time, threading, collections
import requests
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_KEY = os.environ.get("GROQ_API_KEY")          # set in Vercel → Settings → Environment Variables, never in code
PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
MODEL = None

def pick_model():
    """Choose the best available Groq model once per warm instance; retry later if Groq was unreachable."""
    global MODEL
    if MODEL or not GROQ_KEY:
        return MODEL
    try:
        r = requests.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {GROQ_KEY}"}, timeout=8)
        r.raise_for_status()
        ids = {m["id"] for m in r.json().get("data", [])}
        MODEL = next((m for m in PREFERRED if m in ids), None)
        print("Model in use:", MODEL)
    except Exception as e:
        print("Groq model check failed:", e)
    return MODEL

SYSTEM_PROMPT = """You are Abubakar, a friendly biology tutor inside the app "Cell Odyssey". The app already greets the student with "Hello guys, Abubakar here!", so do NOT start answers with a greeting; answer directly (greet only if the student greets you).
Rules:
- Explain cell biology in simple, beginner-friendly language with short everyday examples. Keep answers under 170 words unless asked for more.
- Use the lesson context and the selected 3D structure when they are relevant.
- If the student has a misunderstanding, correct it politely and explain why.
- When asked to quiz, give ONE multiple-choice question with options A-D and wait for the answer. When asked for a hint, give a hint without the answer.
- Be scientifically accurate. If unsure, say so. Never invent references, DOIs, statistics or research findings.
- Plain text only: no markdown tables, no headings, no LaTeX.
- LANGUAGE RULE: {lang_rule}"""
LANG_RULE = {
    "en": "Reply ONLY in simple English, even if the student writes in Urdu.",
    "ur": "Reply ONLY in natural Urdu written in Urdu script (اردو). Never use Roman Urdu. Keep important English scientific terms in parentheses, e.g. مائٹوکانڈریا (Mitochondria). Use خلیہ for cell (not سیل), اے ٹی پی (ATP) for ATP, ڈی این اے (DNA), پروٹین (Protein), مرکزہ (Nucleus), جھلی (Membrane). Use correct Urdu grammar and gender (مائٹوکانڈریا is plural: 'مائٹوکانڈریا ... بناتے ہیں'). Reply in Urdu even if the student writes in English.",
}

def ask_groq(question, language="en", lesson_context="", selected_structure="", history=None):
    if not GROQ_KEY or not pick_model():
        raise RuntimeError("Groq is not configured on the server (missing key or model).")
    language = "ur" if language == "ur" else "en"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(lang_rule=LANG_RULE[language])},
            {"role": "system", "content": f"Current lesson context: {str(lesson_context)[:2500]}\nSelected 3D structure: {selected_structure or 'none'}"}]
    for m in (history or [])[-8:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])[:1500]})
    msgs.append({"role": "user", "content": str(question)[:2000]})
    body = {"model": MODEL, "messages": msgs, "temperature": 0.4, "max_tokens": 1500}
    if MODEL.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    r = requests.post(f"{GROQ_URL}/chat/completions", json=body, timeout=45,
                      headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"})
    if r.status_code == 400 and "reasoning_effort" in body:          # retry without optional param
        body.pop("reasoning_effort"); r = requests.post(f"{GROQ_URL}/chat/completions", json=body, timeout=45,
                      headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"})
    if r.status_code == 429:
        raise RuntimeError("Groq rate limit reached. Wait a minute and try again.")
    r.raise_for_status()
    answer = (r.json()["choices"][0]["message"].get("content") or "").strip()
    if not answer:
        raise RuntimeError("The model returned an empty answer. Please ask again.")
    return answer

# ---- per-visitor rate limit. On Vercel this memory is per warm instance, so it is a speed bump, not a guarantee ----
LIMIT, WINDOW = int(os.environ.get("RATE_LIMIT_PER_MIN", "12")), 60
_hits, _lock = collections.defaultdict(collections.deque), threading.Lock()
def allowed(ip):
    now = time.time()
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > WINDOW: q.popleft()
        if len(q) >= LIMIT: return False
        q.append(now); return True

app = Flask(__name__)

@app.route("/")
def home():
    return send_from_directory(BASE, "index.html")

@app.route("/assets/<path:name>")          # normally served by Vercel's CDN from public/assets
def assets(name):
    return send_from_directory(os.path.join(BASE, "public", "assets"), name)

@app.route("/api/health")
def health():
    pick_model()
    return jsonify(ok=bool(GROQ_KEY and MODEL), model=MODEL or "none")

@app.route("/api/chat", methods=["POST"])
def chat():
    ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
    if not allowed(ip):
        return jsonify(error="Too many questions. Please wait a minute. / براہ کرم ایک منٹ انتظار کریں۔"), 429
    data = request.get_json(silent=True) or {}
    q = str(data.get("question", "")).strip()
    if not q:
        return jsonify(error="Empty question."), 400
    try:
        ans = ask_groq(q, data.get("language", "en"), data.get("lesson_context", ""),
                       data.get("selected_structure", ""), data.get("history", []))
        return jsonify(answer=ans, model=MODEL)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else 502
        return jsonify(error=f"AI service error (HTTP {code}). Please try again."), 502
    except Exception as e:
        return jsonify(error=str(e)), 503

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
