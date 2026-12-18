"""AgroNova Smart Farming Assistant (FA-2)

A Streamlit web app that turns a farmer's location, crop stage and preferences
into short, formatted Gemini advice with a reason ("why") for every step.
It also collects feedback with a quality checklist and shows usage monitoring.

Run locally:   streamlit run app.py
Secrets:       GEMINI_API_KEY in .streamlit/secrets.toml (or Streamlit Cloud > Settings > Secrets)
"""

import datetime as dt
import json
import os
import re
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import streamlit as st

try:
    import google.generativeai as genai
except ImportError:  # the app still opens in demo mode without the library
    genai = None

# ---------------------------------------------------------------------------
# Page setup and design system
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AgroNova · Smart Farming Assistant", page_icon="🌱", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=DM+Sans:wght@400;500;700&display=swap');
:root { --forest:#1F3D2B; --leaf:#6F9460; --sage:#E6EDE0; --cream:#FBF8F1; --wheat:#F2C14E; --clay:#C9673E; --ink:#22301F; --muted:#5A6554; --line:#E4DCCB; }
html, body, [class*="css"], .stMarkdown, p, label, input, textarea, button { font-family: 'DM Sans', sans-serif !important; }
h1, h2, h3, h4, .serif { font-family: 'Fraunces', Georgia, serif !important; color: var(--forest); letter-spacing: -0.01em; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1180px; }
[data-testid="stAppDeployButton"], #MainMenu, footer { display: none !important; }

/* Hero */
.hero { position: relative; overflow: hidden; border-radius: 28px; background: #DCEBE4; min-height: 290px; margin-bottom: 22px; }
.hero svg.bg { position: absolute; inset: 0; width: 100%; height: 100%; }
.hero .copy { position: relative; padding: 34px 38px; max-width: 610px; }
.hero .eyebrow { display: inline-block; background: var(--cream); color: var(--clay); font-weight: 700; font-size: .78rem;
  letter-spacing: .14em; text-transform: uppercase; padding: 6px 14px; border-radius: 999px; }
.hero h1 { font-size: 2.9rem; line-height: 1.02; margin: 14px 0 10px 0; color: var(--forest); }
.hero p { font-size: 1.08rem; color: #2C3B2A; margin: 0 0 16px 0; }
.stat { display: inline-block; background: rgba(251,248,241,.92); border-radius: 14px; padding: 8px 14px; margin: 0 8px 8px 0;
  font-size: .9rem; color: var(--forest); box-shadow: 0 4px 14px rgba(31,61,43,.08); }
.stat b { font-family: 'Fraunces', serif; font-size: 1.15rem; margin-right: 4px; }

/* Section labels */
.step { display: flex; align-items: center; gap: 10px; margin: 6px 0 4px 0; }
.step .n { width: 30px; height: 30px; border-radius: 50%; background: var(--forest); color: var(--cream); display: flex;
  align-items: center; justify-content: center; font-weight: 700; font-size: .9rem; flex: none; }
.step .t { font-family: 'Fraunces', serif; font-size: 1.2rem; color: var(--forest); }
.step .s { color: var(--muted); font-size: .88rem; }

/* Form and widgets */
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 24px; padding: 22px 24px 18px 24px;
  box-shadow: 0 10px 30px rgba(31,61,43,.06); }
.stButton > button, .stDownloadButton > button { border-radius: 999px !important; font-weight: 600 !important; }
[data-testid="stFormSubmitButton"] > button { border-radius: 16px !important; padding: .8rem 1rem !important; font-size: 1.05rem !important;
  background: var(--forest) !important; border: none !important; color: var(--cream) !important; }
[data-testid="stFormSubmitButton"] > button:hover { background: #2C5A3E !important; }
div[data-testid="stTabs"] button p { font-size: 1rem; font-weight: 600; }

/* Answer */
.answer-head { background: var(--forest); color: var(--cream); border-radius: 24px 24px 0 0; padding: 20px 24px; }
.answer-head h3 { color: var(--cream) !important; margin: 0 0 8px 0; font-size: 1.5rem; }
.chip { display: inline-block; background: rgba(251,248,241,.16); color: #EAF1E4; border-radius: 999px; padding: 3px 11px;
  margin: 0 6px 6px 0; font-size: .82rem; }
.summary { background: #F7EDCF; border-radius: 0 0 24px 24px; padding: 18px 24px; color: #2C3B2A; font-size: 1.06rem;
  line-height: 1.55; margin-bottom: 18px; }
.rec { display: flex; gap: 16px; background: #FFFFFF; border: 1px solid var(--line); border-radius: 20px; padding: 18px 20px;
  margin-bottom: 12px; box-shadow: 0 6px 18px rgba(31,61,43,.05); }
.rec .num { width: 40px; height: 40px; border-radius: 14px; background: var(--sage); color: var(--forest); flex: none; display: flex;
  align-items: center; justify-content: center; font-family: 'Fraunces', serif; font-size: 1.25rem; font-weight: 600; }
.rec h4 { margin: 2px 0 6px 0; font-size: 1.15rem; }
.rec .act { color: #2C3B2A; line-height: 1.55; }
.why { background: #F1F6EC; border-radius: 12px; padding: 9px 13px; margin-top: 10px; color: #2F4A2A; font-size: .95rem; }
.box { border-radius: 20px; padding: 16px 20px; height: 100%; }
.box.warn { background: #FBE6DA; color: #4A2617; }
.box.unsure { background: #EEF1F4; color: #2E3A46; }
.box.help { background: var(--sage); color: var(--forest); }
.box h5 { font-family: 'Fraunces', serif; margin: 0 0 8px 0; font-size: 1.05rem; }
.box ul { margin: 0; padding-left: 18px; }
.empty { text-align: center; border: 2px dashed var(--line); border-radius: 24px; padding: 30px 20px; color: var(--muted); background: #FFFDF8; }
.howrow { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; margin-top: 14px; }
.howrow div { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; padding: 10px 14px; font-size: .9rem; color: var(--ink); }
.demo { background: #E8F1FB; color: #1E4468; border-radius: 14px; padding: 10px 14px; margin-bottom: 12px; font-size: .92rem; }
.foot { text-align: center; color: var(--muted); font-size: .85rem; margin-top: 34px; }

@media (max-width: 760px) {
  .hero { min-height: 0; padding-bottom: 120px; } .hero svg.bg { top: auto; bottom: 0; height: 130px; }
  .hero .copy { padding: 24px 20px 6px 20px; } .hero h1 { font-size: 2.1rem; }
  .hero p { font-size: .98rem; } .rec { padding: 14px; gap: 12px; } .rec .num { width: 34px; height: 34px; font-size: 1.05rem; }
  [data-testid="stForm"] { padding: 16px 14px; }
}

/* ---------- Motion and interactivity ---------- */
.stApp { background: linear-gradient(120deg, #FBF8F1, #F1F6EC, #FDF3E1, #EEF5F1); background-size: 300% 300%;
  animation: skyshift 22s ease-in-out infinite; }
@keyframes skyshift { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
.leaves { position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden; }
.leaves span { position: absolute; top: -40px; font-size: 22px; opacity: .55; animation: fall linear infinite; }
.leaves span:nth-child(1) { left: 6%;  animation-duration: 19s; animation-delay: 0s; }
.leaves span:nth-child(2) { left: 22%; animation-duration: 24s; animation-delay: 6s; font-size: 16px; }
.leaves span:nth-child(3) { left: 41%; animation-duration: 21s; animation-delay: 11s; }
.leaves span:nth-child(4) { left: 63%; animation-duration: 26s; animation-delay: 3s; font-size: 18px; }
.leaves span:nth-child(5) { left: 81%; animation-duration: 20s; animation-delay: 14s; }
.leaves span:nth-child(6) { left: 93%; animation-duration: 28s; animation-delay: 8s; font-size: 15px; }
@keyframes fall { 0% { transform: translate(0, -40px) rotate(0deg); } 50% { transform: translate(40px, 50vh) rotate(160deg); }
  100% { transform: translate(-20px, 105vh) rotate(320deg); } }
.block-container { position: relative; z-index: 1; }

.hero .sun { transform-box: fill-box; transform-origin: center; animation: glow 4s ease-in-out infinite; }
.hero .rays { transform-box: fill-box; transform-origin: center; animation: spin 30s linear infinite; }
@keyframes glow { 0%,100% { transform: scale(1); } 50% { transform: scale(1.08); } }
@keyframes spin { to { transform: rotate(360deg); } }
.hero .clouds { animation: drift 26s ease-in-out infinite alternate; }
@keyframes drift { from { transform: translateX(-60px); } to { transform: translateX(80px); } }
.hero .sway { transform-box: fill-box; transform-origin: bottom center; animation: sway 3.2s ease-in-out infinite; }
.hero .sway.slow { animation-duration: 5s; }
@keyframes sway { 0%,100% { transform: rotate(-3deg); } 50% { transform: rotate(3deg); } }
.hero .rows { animation: rowpulse 6s ease-in-out infinite; }
@keyframes rowpulse { 0%,100% { opacity: .45; } 50% { opacity: .7; } }
.hero .copy > * { animation: rise .8s cubic-bezier(.2,.8,.2,1) backwards; }
.hero .copy > *:nth-child(2) { animation-delay: .1s; } .hero .copy > *:nth-child(3) { animation-delay: .2s; }
.hero .copy > .stat { animation-delay: .3s; }
.stat { transition: transform .25s, box-shadow .25s; } .stat:hover { transform: translateY(-3px) scale(1.04); box-shadow: 0 10px 22px rgba(31,61,43,.16); }

@keyframes rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
[data-testid="stForm"] { animation: rise .7s .15s cubic-bezier(.2,.8,.2,1) backwards; transition: box-shadow .3s; }
[data-testid="stForm"]:focus-within { box-shadow: 0 16px 40px rgba(31,61,43,.14); }
.step .n { transition: transform .3s; } .step:hover .n { transform: rotate(-12deg) scale(1.12); }
.stButton > button { transition: transform .2s, box-shadow .2s, background .2s !important; }
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 18px rgba(31,61,43,.15); }
[data-testid="stFormSubmitButton"] > button { position: relative; overflow: hidden; transition: transform .2s !important; }
[data-testid="stFormSubmitButton"] > button:hover { transform: translateY(-2px); }
[data-testid="stFormSubmitButton"] > button::after { content: ""; position: absolute; top: 0; left: -60%; width: 40%; height: 100%;
  background: linear-gradient(100deg, transparent, rgba(255,255,255,.28), transparent); animation: shine 3.5s ease-in-out infinite; }
@keyframes shine { 0% { left: -60%; } 60%,100% { left: 130%; } }

.answer-head { background: linear-gradient(120deg, #1F3D2B, #2F5A3D, #1F3D2B); background-size: 200% 200%;
  animation: skyshift 10s ease infinite, rise .6s both; }
.summary { animation: rise .6s .1s both; }
.rec { animation: rise .6s backwards; transition: transform .25s, box-shadow .25s, border-color .25s; }
.rec:hover { transform: translateY(-4px); box-shadow: 0 14px 30px rgba(31,61,43,.12); border-color: #9DBB88; }
.rec:hover .num { background: var(--forest); color: var(--cream); }
.rec .num { transition: background .25s, color .25s; }
.box { animation: rise .6s .2s backwards; transition: transform .25s; } .box:hover { transform: translateY(-3px); }
.empty .bob { display: inline-block; animation: bob 2.6s ease-in-out infinite; }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-8px); } }
.howrow div { transition: transform .25s, background .25s; } .howrow div:hover { transform: translateY(-3px); background: var(--sage); }

@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)

HERO_SVG = """<svg class="bg" viewBox="0 0 1200 300" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">
<rect width="1200" height="300" fill="#DCEBE4"/>
<g transform="translate(1040 70)"><g class="sun" fill="#F2C14E"><circle class="core" r="40"/>
<g class="rays" opacity=".5"><rect x="-4" y="-66" width="8" height="16" rx="4"/><rect x="-4" y="50" width="8" height="16" rx="4"/>
<rect x="50" y="-4" width="16" height="8" rx="4"/><rect x="-66" y="-4" width="16" height="8" rx="4"/></g></g></g>
<g class="clouds" fill="#FBF8F1"><ellipse cx="820" cy="60" rx="46" ry="18"/><ellipse cx="850" cy="48" rx="30" ry="20"/>
<ellipse cx="1150" cy="150" rx="40" ry="15"/></g>
<path d="M0 190 Q300 140 620 175 T1200 160 V300 H0Z" fill="#C9DBB8"/>
<path d="M0 220 Q420 170 760 200 T1200 190 V300 H0Z" fill="#9DBB88"/>
<g transform="translate(930 205)"><path d="M-34 0 V-38 L0 -64 L34 -38 V0Z" fill="#D9825B"/><rect x="-11" y="-26" width="22" height="26" fill="#FBF8F1"/></g>
<g transform="translate(1020 208)"><g class="sway slow"><rect x="-3" y="-20" width="6" height="20" fill="#7A5A3C"/><circle cy="-34" r="20" fill="#6F9460"/></g></g>
<g transform="translate(860 210)"><g class="sway slow"><rect x="-3" y="-16" width="6" height="16" fill="#7A5A3C"/><circle cy="-28" r="16" fill="#6F9460"/></g></g>
<path d="M0 250 Q600 200 1200 250 V300 H0Z" fill="#6F9460"/>
<g class="rows" stroke="#4C6B42" stroke-width="5" opacity=".55" fill="none">
<path d="M620 300 Q760 250 900 236"/><path d="M720 300 Q840 254 960 238"/><path d="M820 300 Q920 258 1020 240"/>
<path d="M920 300 Q1000 262 1080 244"/><path d="M1020 300 Q1080 266 1140 248"/></g>
<g transform="translate(1110 292)"><g class="sway"><path d="M0 0 V-58" stroke="#4C6B42" stroke-width="4"/>
<path d="M0 -22 q-22 -6 -28 -22 q20 0 28 14 M0 -38 q20 -6 26 -22 q-20 2 -26 14" fill="#6F9460"/>
<circle cx="-13" cy="-14" r="9" fill="#D9825B"/><circle cx="12" cy="-30" r="8" fill="#E0694A"/></g></g>
</svg>"""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURES = {
    "🌾 Crop recommendation": "Recommend suitable crops to plant, with planting window and water need.",
    "🐛 Pest & disease help": "Diagnose the likely pest or disease from the symptoms and give treatment steps, organic first.",
    "🌦️ Weather-based actions": "Give day-by-day farm actions for the weather described (irrigation, harvest timing, protection).",
    "🧪 Soil & fertilizer advice": "Advise on soil improvement and fertilizer, with simple per-acre amounts where safe.",
    "♻️ Sustainable farming tips": "Give eco-friendly, low-cost practices (water saving, composting, natural pest control).",
}
COUNTRIES = ["India", "Ghana", "Canada", "United States", "Kenya", "Italy", "Brazil", "Other"]
STAGES = ["Planning / before sowing", "Sowing / planting", "Seedling", "Vegetative growth",
          "Flowering", "Fruiting / grain filling", "Harvest", "After harvest / storage"]
PREFERENCES = ["Organic only", "Low water", "Low cost", "No machinery", "Rain-fed (no irrigation)"]
FARM_SIZES = ["Under 2 ha (smallholder)", "2 to 20 ha", "20 to 200 ha", "Over 200 ha (large field farm)"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
LANGUAGES = ["English", "Hindi", "Marathi", "Tamil", "Telugu", "Gujarati", "French", "Twi", "Spanish", "Swahili", "Italian"]
LOCAL_EXPERT = {
    "India": "your nearest Krishi Vigyan Kendra (KVK) or the Kisan Call Centre (1800-180-1551)",
    "Ghana": "your district Ministry of Food and Agriculture (MoFA) extension officer",
    "Canada": "your provincial agriculture ministry crop specialist (e.g. OMAFA in Ontario)",
    "United States": "your local Cooperative Extension office",
    "Kenya": "your county agricultural extension officer",
    "Italy": "the regional plant health service (Servizio Fitosanitario Regionale)",
    "Brazil": "your local EMATER / Embrapa extension office",
    "Other": "your local agricultural extension office",
}
EXAMPLES = {
    "India · Maharashtra cotton": dict(country="India", region="Jalna, Maharashtra", feature="🐛 Pest & disease help",
        crop="Cotton", stage="Flowering", prefs=["Organic only"], language="English", month="September", farm_size=FARM_SIZES[0],
        question="I see pink larvae inside the cotton bolls and some flowers look like rosettes. What should I do?"),
    "Ghana · Ashanti maize": dict(country="Ghana", region="Ejura, Ashanti Region", feature="🐛 Pest & disease help",
        crop="Maize", stage="Vegetative growth", prefs=["Low cost"], language="English", month="May", farm_size=FARM_SIZES[0],
        question="Many maize leaves have ragged holes and there is sawdust-like waste in the funnel. What is it and how do I control it?"),
    "Canada · Saskatchewan canola": dict(country="Canada", region="Saskatoon, Saskatchewan", feature="🌦️ Weather-based actions",
        crop="Canola", stage="Seedling", prefs=["Low cost"], language="English", month="May", farm_size=FARM_SIZES[3],
        question="A frost of -3°C is forecast tonight and my canola just emerged. What should I do this week?"),
    "India · Rajasthan kharif": dict(country="India", region="Jodhpur, Rajasthan", feature="🌾 Crop recommendation",
        crop="Not decided", stage="Planning / before sowing", prefs=["Rain-fed (no irrigation)", "Low water"], language="Hindi", month="July", farm_size=FARM_SIZES[0],
        question="What should I grow in August on sandy soil with only monsoon rain?"),
}
MODEL_PREFERENCE = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest", "gemini-1.5-flash"]
FEEDBACK_FILE = "feedback_log.csv"
CHECKLIST = [
    "Advice is specific to my region",
    "Reasons (why) are valid and logical",
    "Language is simple enough for a farmer",
    "Not too generic or too technical",
    "No misleading or unsafe advice",
]

# ---------------------------------------------------------------------------
# Session state (usage monitoring lives here)
# ---------------------------------------------------------------------------
for key, default in {"history": [], "feedback": [], "last": None}.items():
    st.session_state.setdefault(key, default)


def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


API_KEY = get_api_key()


@st.cache_resource(show_spinner=False)
def available_models(api_key):
    """Flash models this key can use, best first. Gemini 1.5 is retired, so newer Flash models come first."""
    genai.configure(api_key=api_key)
    names = [m.name.replace("models/", "") for m in genai.list_models()
             if "generateContent" in getattr(m, "supported_generation_methods", [])]
    flash = [n for n in names if "flash" in n and "image" not in n and "tts" not in n and "live" not in n]
    ordered = [m for m in MODEL_PREFERENCE if m in flash] + sorted(m for m in flash if m not in MODEL_PREFERENCE)
    return ordered or names


@st.cache_data(show_spinner=False)
def load_samples():
    try:
        with open("samples.json", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


# ---------------------------------------------------------------------------
# Prompt building (prompt engineering from FA-1, optimized in FA-2)
# ---------------------------------------------------------------------------
PROVINCE_HELP = {
    "saskatchewan": "the Saskatchewan Ministry of Agriculture's Agriculture Knowledge Centre",
    "alberta": "Alberta Agriculture's Ag-Info Centre",
    "manitoba": "Manitoba Agriculture's crop specialists",
    "ontario": "OMAFA (Ontario Ministry of Agriculture, Food and Agribusiness) crop specialists",
    "quebec": "your regional MAPAQ agronomist",
}


def local_expert(d):
    """Validation fix: pick the right local office for the crop and province."""
    region = d["region"].lower()
    if d["country"] == "Ghana" and "cocoa" in d["crop"].lower():
        return "your Ghana Cocoa Board (COCOBOD) Cocoa Health and Extension Division (CHED) officer"
    if d["country"] == "Canada":
        for prov, office in PROVINCE_HELP.items():
            if prov in region:
                return office
    return LOCAL_EXPERT.get(d["country"], LOCAL_EXPERT["Other"])


def build_prompt(d):
    expert = local_expert(d)
    prefs = ", ".join(d["prefs"]) if d["prefs"] else "none stated"
    organic = "Organic only" in d["prefs"]
    chem_rule = ("The farmer is ORGANIC ONLY: give only organic or cultural methods, never a synthetic chemical."
                 if organic else
                 "Put organic and low-cost options first. If a chemical is truly needed (or is the official "
                 "recommendation), name its active ingredient and tell the farmer to check the label and local approval.")
    return f"""You are an experienced agronomist advising a farmer.

FARM CONTEXT
- Location: {d['region']}, {d['country']}
- Month the farmer will act in: {d['month']}
- Farm size: {d['farm_size']}
- Crop: {d['crop']}
- Crop stage: {d['stage']}
- Farmer preferences / limits: {prefs}

TASK ({d['feature']}): {FEATURES[d['feature']]}
Farmer's question: {d['question'] or 'Give the most useful advice for this context.'}

RULES
1. Advice must fit this exact location, month, farm size and crop stage. Name local varieties, pests or practices where you are confident.
2. Where an official extension recommendation exists for this region (sowing window, pest threshold, approved control), follow it and say so.
3. Give 3 to 5 recommendations. Each has a short title, one clear action the farmer can do this week, and a one-sentence "why". Actions must be practical for this farm size.
4. {chem_rule}
5. Use simple words a farmer with little schooling understands. No jargon without explaining it.
6. If you are not sure (exact pest, local rules, doses), say so in "uncertainty" and do not guess numbers.
7. Write every text field in {d['language']}.
8. End by naming who to contact locally: {expert}.

Return ONLY JSON in this shape:
{{"summary": "one or two sentences",
  "recommendations": [{{"title": "...", "action": "...", "why": "..."}}],
  "cautions": ["..."],
  "uncertainty": "what you could not be sure about",
  "local_help": "who to contact and why"}}"""


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return repair_json(text)


def repair_json(text):
    """Validation fix: Gemini once returned {"title: "..."} (a missing quote). Rebuild the answer field by field."""
    def grab(key, src):
        m = re.search(r'"?' + key + r'"?\s*:\s*"((?:[^"\\]|\\.)*)"', src)
        return m.group(1) if m else ""
    recs = []
    for block in re.findall(r"\{[^{}]*\}", text):
        if "action" in block:
            recs.append({"title": grab("title", block), "action": grab("action", block), "why": grab("why", block)})
    if not recs:
        return None
    cautions = re.search(r'"cautions"\s*:\s*\[(.*?)\]', text, re.S)
    return {"summary": grab("summary", text), "recommendations": recs,
            "cautions": re.findall(r'"((?:[^"\\]|\\.)*)"', cautions.group(1)) if cautions else [],
            "uncertainty": grab("uncertainty", text), "local_help": grab("local_help", text)}


def ask_gemini(prompt, model_name, temperature, max_tokens):
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel(model_name)
    config = genai.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
    )
    start = time.time()
    response = model.generate_content(prompt, generation_config=config)
    latency = time.time() - start
    try:
        text = response.text
    except Exception:
        text = ""
    usage = getattr(response, "usage_metadata", None)
    tokens = getattr(usage, "total_token_count", None) if usage else None
    return text, latency, tokens


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def step_label(n, title, sub):
    st.markdown(f'<div class="step"><div class="n">{n}</div><div><div class="t">{title}</div>'
                f'<div class="s">{sub}</div></div></div>', unsafe_allow_html=True)


def render_answer(d, ans, demo=False):
    chips = [d["feature"], d["stage"], d.get("month", ""), d.get("farm_size", ""), d["language"], *d["prefs"]]
    st.markdown(
        f'<div class="answer-head"><h3>Advice for {esc(d["crop"])} · {esc(d["region"])}, {esc(d["country"])}</h3>'
        + "".join(f'<span class="chip">{esc(c)}</span>' for c in chips if c) + "</div>"
        f'<div class="summary"><b>In short:</b> {esc(ans.get("summary", ""))}</div>',
        unsafe_allow_html=True,
    )
    if demo:
        st.markdown('<div class="demo">ℹ️ <b>Demo mode.</b> No API key is set on this copy, so this is a real Gemini '
                    'answer saved from our validation tests.</div>', unsafe_allow_html=True)
    st.markdown("#### ✅ What to do this week")
    for i, rec in enumerate(ans.get("recommendations", []), 1):
        st.markdown(
            f'<div class="rec" style="animation-delay:{0.15 + i * 0.12:.2f}s"><div class="num">{i}</div><div><h4>{esc(rec.get("title", ""))}</h4>'
            f'<div class="act">{esc(rec.get("action", ""))}</div>'
            f'<div class="why">💡 <b>Why:</b> {esc(rec.get("why", ""))}</div></div></div>',
            unsafe_allow_html=True,
        )
    cautions = [c for c in ans.get("cautions", []) if c]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="box warn"><h5>⚠️ Be careful</h5><ul>'
                    + "".join(f"<li>{esc(c)}</li>" for c in cautions) + "</ul></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="box unsure"><h5>🤔 What the AI was not sure about</h5>'
                    f'{esc(ans.get("uncertainty", "Nothing flagged."))}</div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="box help"><h5>📞 Ask a local expert</h5>{esc(ans.get("local_help", ""))}</div>',
                    unsafe_allow_html=True)


def answer_as_text(d, ans):
    lines = [f"AgroNova advice: {d['crop']} in {d['region']}, {d['country']}", "",
             f"In short: {ans.get('summary', '')}", ""]
    for i, rec in enumerate(ans.get("recommendations", []), 1):
        lines += [f"{i}. {rec.get('title', '')}", f"   Do: {rec.get('action', '')}", f"   Why: {rec.get('why', '')}", ""]
    if ans.get("cautions"):
        lines += ["Be careful:"] + [f"- {c}" for c in ans["cautions"]] + [""]
    if ans.get("local_help"):
        lines += [f"Local help: {ans['local_help']}"]
    return "\n".join(lines)


def save_feedback(row):
    st.session_state.feedback.append(row)
    try:  # also keep a CSV log (on Streamlit Cloud this resets when the app restarts)
        pd.DataFrame([row]).to_csv(FEEDBACK_FILE, mode="a", header=not os.path.exists(FEEDBACK_FILE), index=False)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Sidebar: settings (for testing) + live usage monitor
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌱 AgroNova")
    st.caption("Smart Farming Assistant · FA-2 prototype")
    models = []
    if API_KEY and genai:
        try:
            models = available_models(API_KEY)
        except Exception as err:
            st.error(f"Could not reach Gemini: {err}")
    if models:
        st.success("Live: connected to Google Gemini", icon="✅")
    else:
        st.warning("Demo mode: add GEMINI_API_KEY in Streamlit secrets to go live.", icon="⚠️")
    with st.expander("⚙️ Model settings", expanded=False):
        model_name = st.selectbox("Gemini model", models or MODEL_PREFERENCE[:1], index=0,
                                  help="Gemini 1.5 is retired, so the newest available Flash model is used.")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1,
                                help="Low = steady, factual advice. High = more varied wording, more risk of mistakes.")
        max_tokens = st.slider("Max output tokens", 256, 4096, 2048, 128,
                               help="Caps answer length. Newer models also spend tokens thinking, so keep this above 1,000.")
    monitor = st.container()  # filled at the end of the run, so counts include this question

# ---------------------------------------------------------------------------
# Hero (with a drifting-leaves background layer)
# ---------------------------------------------------------------------------
st.markdown('<div class="leaves" aria-hidden="true"><span>🍃</span><span>🌿</span><span>🍂</span>'
            '<span>🍃</span><span>🌾</span><span>🍃</span></div>', unsafe_allow_html=True)
st.markdown(
    f"""<div class="hero">{HERO_SVG}<div class="copy">
    <span class="eyebrow">AgroNova · Powered by Google Gemini</span>
    <h1>Smart Farming Assistant</h1>
    <p>Tell us where you farm and what you grow. Get short, local advice you can act on this week,
    with a reason for every step.</p>
    <span class="stat"><b>5</b>farm tools</span><span class="stat"><b>11</b>languages</span>
    <span class="stat"><b>3</b>pilot countries</span></div></div>""",
    unsafe_allow_html=True,
)

tab_ask, tab_insights, tab_about = st.tabs(["💬 Ask for advice", "📊 Feedback & usage", "ℹ️ How it works"])

# ---------------------------------------------------------------------------
# Tab 1: Ask
# ---------------------------------------------------------------------------
with tab_ask:
    st.markdown("**Try a farmer's question** · tap one to fill the form")
    flags = {"India": "🇮🇳", "Ghana": "🇬🇭", "Canada": "🇨🇦"}
    ex_cols = st.columns(len(EXAMPLES))
    for col, (label, ex) in zip(ex_cols, EXAMPLES.items()):
        if col.button(f"{flags.get(ex['country'], '🌍')} {label.split(' · ')[1]}", use_container_width=True,
                      help=ex["question"]):
            for k, v in ex.items():
                st.session_state[f"in_{k}"] = v
            st.rerun()

    with st.form("ask_form"):
        step_label(1, "Your farm", "Where you farm and how big it is")
        a, b, c = st.columns([1, 1.4, 1])
        country = a.selectbox("Country", COUNTRIES, key="in_country")
        region = b.text_input("District / region", placeholder="e.g. Ejura, Ashanti Region", key="in_region")
        farm_size = c.selectbox("Farm size", FARM_SIZES, key="in_farm_size")

        step_label(2, "Your crop", "What you grow and when you will act")
        a, b, c = st.columns(3)
        crop = a.text_input("Crop", placeholder="e.g. Maize", key="in_crop")
        stage = b.selectbox("Crop stage", STAGES, key="in_stage")
        month = c.selectbox("Month you will act in", MONTHS, index=dt.date.today().month - 1, key="in_month")

        step_label(3, "What you need", "Pick a tool, your preferences and answer language")
        feature = st.pills("Help with", list(FEATURES), selection_mode="single", default=list(FEATURES)[0],
                           key="in_feature")
        prefs = st.pills("Preferences (optional)", PREFERENCES, selection_mode="multi", key="in_prefs")
        a, b = st.columns([2.2, 1])
        question = a.text_area("Describe what you see or want to decide (optional)", height=96, key="in_question",
                               placeholder="e.g. Many leaves have ragged holes and there is sawdust in the funnel.")
        language = b.selectbox("Answer language", LANGUAGES, key="in_language")
        submitted = st.form_submit_button("🌾  Get my farm advice", use_container_width=True)

    if submitted:
        feature = feature or list(FEATURES)[0]
        if not region.strip() or not crop.strip():
            st.warning("Please add your **district / region** and **crop** so the advice fits your farm.", icon="📍")
        else:
            data = dict(country=country, region=region.strip(), feature=feature, crop=crop.strip(), stage=stage,
                        prefs=prefs or [], language=language, question=question.strip(), month=month, farm_size=farm_size)
            prompt = build_prompt(data)
            answer, mode, seconds, tokens = None, "live", 0.0, None
            if API_KEY and genai and models:
                with st.status("Preparing your advice…", expanded=True) as status:
                    st.write(f"📍 Adding farm context: {data['region']}, {data['crop']}, {data['stage']}, {data['month']}")
                    st.write(f"🤖 Asking Gemini ({model_name})…")
                    try:
                        text, seconds, tokens = ask_gemini(prompt, model_name, temperature, max_tokens)
                        st.write("🧹 Formatting the answer into clear steps…")
                        answer = parse_json(text) if text else None
                        if answer:
                            status.update(label=f"Advice ready in {seconds:.1f} s", state="complete", expanded=False)
                        else:
                            status.update(label="The reply was empty or cut off", state="error")
                            st.error("Try raising **Max output tokens** in the sidebar settings.")
                    except Exception as err:
                        status.update(label="Gemini request failed", state="error")
                        st.error(f"{err}")
            else:
                samples = load_samples()
                match = next((s for s in samples.values() if s["country"] == country and s["feature"] == feature), None)
                match = match or (next(iter(samples.values())) if samples else None)
                if match:
                    answer, mode = match["answer"], "demo"
                else:
                    st.error("No API key and no saved samples found.")
            if answer:
                st.session_state.last = dict(data=data, answer=answer, mode=mode, prompt=prompt, model=model_name,
                                             rated=False)
                st.session_state.history.append(dict(
                    time=dt.datetime.now().strftime("%H:%M:%S"), country=country, feature=feature.split(" ", 1)[1],
                    crop=data["crop"], language=language, mode=mode, model=model_name if mode == "live" else "saved sample",
                    temperature=temperature, seconds=round(seconds, 2), tokens=tokens))

    last = st.session_state.last
    st.markdown("<br>", unsafe_allow_html=True)
    if not last:
        st.markdown(
            """<div class="empty"><div style="font-size:2.4rem"><span class="bob">🌾</span></div>
            <div class="serif" style="font-size:1.3rem;color:#1F3D2B">Your advice will appear here</div>
            <div>Fill in the three steps above, or tap one of the example questions.</div>
            <div class="howrow"><div>1 · Tell us about your farm</div><div>2 · Gemini drafts local advice</div>
            <div>3 · Get clear steps with reasons</div></div></div>""",
            unsafe_allow_html=True,
        )
    else:
        d = last["data"]
        render_answer(d, last["answer"], demo=last["mode"] == "demo")
        st.markdown("<br>", unsafe_allow_html=True)
        a, b = st.columns([1, 2])
        a.download_button("⬇️ Download advice", answer_as_text(d, last["answer"]), file_name="agronova_advice.txt",
                          use_container_width=True)
        with b.expander("🔍 See the exact prompt sent to Gemini"):
            st.code(last["prompt"], language="text")

        st.markdown("#### Was this advice helpful?")
        thumbs = st.feedback("thumbs", key=f"thumbs_{len(st.session_state.history)}")
        if thumbs is not None and not last.get("rated"):
            save_feedback(dict(time=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), country=d["country"],
                               feature=d["feature"].split(" ", 1)[1], rating=5 if thumbs == 1 else 1,
                               comment="quick thumbs", **{item: thumbs == 1 for item in CHECKLIST}))
            last["rated"] = True
            st.toast("Thanks for the quick rating!", icon="🙏")
        with st.expander("📝 Rate it in detail with our 5-point quality checklist"):
            with st.form("feedback_form", clear_on_submit=True):
                checks = {item: st.checkbox(item) for item in CHECKLIST}
                rating = st.slider("Overall usefulness", 1, 5, 4)
                comment = st.text_input("Comment (optional)")
                if st.form_submit_button("Submit feedback", use_container_width=True):
                    save_feedback(dict(time=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), country=d["country"],
                                       feature=d["feature"].split(" ", 1)[1], rating=rating, comment=comment,
                                       **{item: checks[item] for item in CHECKLIST}))
                    st.success("Thank you! Your feedback helps us improve the assistant.", icon="🌱")

# ---------------------------------------------------------------------------
# Tab 2: Feedback & usage
# ---------------------------------------------------------------------------
def bar(series, title, color, xlabel, xlim=None, size=(5.2, 2.8)):
    fig, ax = plt.subplots(figsize=size)
    series.plot.barh(ax=ax, color=color)
    ax.set_title(title, loc="left", fontsize=12, color="#1F3D2B")
    ax.set_xlabel(xlabel); ax.set_ylabel("")
    ax.spines[["top", "right"]].set_visible(False)
    if xlim:
        ax.set_xlim(*xlim)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


with tab_insights:
    hist, fb_rows = st.session_state.history, st.session_state.feedback
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Questions asked", len(hist))
    live = [h for h in hist if h["mode"] == "live"]
    m2.metric("Avg response time", f"{sum(h['seconds'] for h in live) / len(live):.1f} s" if live else "–")
    m3.metric("Feedback received", len(fb_rows))
    m4.metric("Avg rating", f"{sum(f['rating'] for f in fb_rows) / len(fb_rows):.1f} / 5" if fb_rows else "–")

    if hist:
        hist_df = pd.DataFrame(hist)
        a, b = st.columns(2)
        a.pyplot(bar(hist_df["country"].value_counts(), "Questions by country", "#6F9460", "Questions"))
        b.pyplot(bar(hist_df["feature"].value_counts(), "Questions by tool", "#D9825B", "Questions"))
        with st.expander("Usage log"):
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.info("Ask a question on the first tab to see usage here.", icon="📊")

    st.markdown("#### Quality checklist results")
    if fb_rows:
        fb = pd.DataFrame(fb_rows)
        st.pyplot(bar(fb[CHECKLIST].mean().mul(100).round(0), "Checklist pass rate (%)", "#1F3D2B",
                      "% of rated answers that passed", xlim=(0, 100), size=(10, 3.2)))
        st.dataframe(fb, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download feedback (CSV)", fb.to_csv(index=False), "feedback_log.csv")
    else:
        st.caption("No feedback yet. Rate an answer on the first tab.")

# ---------------------------------------------------------------------------
# Tab 3: How it works
# ---------------------------------------------------------------------------
with tab_about:
    a, b = st.columns([1.3, 1])
    with a:
        st.markdown(
            """
#### How the assistant works
1. **You describe your farm**: country, district, farm size, crop, stage, month, preferences and language.
2. **The app builds a structured prompt** with a role, your farm context, the task and 8 rules
   (fit your region, follow official guidance, 3 to 5 actions with a reason, respect organic-only, simple words,
   admit uncertainty, answer in your language, name a local expert).
3. **Gemini answers in JSON**, so every reply has the same parts.
4. **The app formats it** into a summary, numbered actions with a **why**, cautions and who to call.
5. **You rate it**, and the usage monitor tracks questions, speed and feedback.
            """
        )
    with b:
        st.markdown(
            """
#### Settings we chose
- **Temperature 0.3**: steady, factual advice.
- **Max output tokens 2,048**: room for a full answer.
- **JSON mode** plus a repair step if a reply is broken.

#### Safety
This is general guidance, not a guarantee. Always read pesticide labels, follow local rules,
and confirm with your local extension officer before spending money.
            """
        )

st.markdown('<div class="foot">🌱 AgroNova Smart Farming Assistant · Built with Streamlit and Google Gemini · '
            'Advice is general guidance; confirm with your local extension office.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar usage monitor (drawn last so it includes the question just asked)
# ---------------------------------------------------------------------------
with monitor:
    st.markdown("#### 📊 This session")
    c1, c2 = st.columns(2)
    c1.metric("Questions", len(st.session_state.history))
    c2.metric("Feedback", len(st.session_state.feedback))
    st.caption("Full charts are on the Feedback & usage tab.")
