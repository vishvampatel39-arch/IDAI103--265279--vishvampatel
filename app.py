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
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AgroNova Smart Farming Assistant", page_icon="🌱", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1200px;}
    .hero {background: linear-gradient(120deg, #1F3D2B 0%, #3E6B4A 100%); color: #FBF8F1;
           border-radius: 22px; padding: 26px 30px; margin-bottom: 18px;}
    .hero h1 {color: #FBF8F1; margin: 0 0 6px 0; font-size: 2.1rem;}
    .hero p {margin: 0; color: #DCE8D9; font-size: 1.05rem;}
    .rec {background: #FFFFFF; border: 1px solid #E4DCCB; border-left: 6px solid #6F9460;
          border-radius: 14px; padding: 14px 18px; margin-bottom: 12px;}
    .rec h4 {margin: 0 0 6px 0; color: #1F3D2B;}
    .why {background: #F3F7EF; border-radius: 10px; padding: 8px 12px; margin-top: 8px; color: #2F3E2C;}
    .summary {background: #F7EDCF; border-radius: 14px; padding: 14px 18px; margin-bottom: 14px; color: #2F3E2C;}
    .caution {background: #F6E1D2; border-radius: 14px; padding: 12px 18px; margin: 6px 0 12px 0; color: #4A2A1A;}
    .pill {display: inline-block; background: #E6EDE0; color: #1F3D2B; border-radius: 999px;
           padding: 2px 10px; margin: 0 6px 6px 0; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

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
for key, default in {"history": [], "feedback": [], "last": None, "form": {}}.items():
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
# Rendering
# ---------------------------------------------------------------------------
def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def render_answer(ans, demo=False):
    if demo:
        st.info("Demo mode: this is a saved answer from our validation tests (no API key is set on this copy of the app).")
    st.markdown(f'<div class="summary"><b>Summary.</b> {esc(ans.get("summary", ""))}</div>', unsafe_allow_html=True)
    for i, rec in enumerate(ans.get("recommendations", []), 1):
        st.markdown(
            f'<div class="rec"><h4>{i}. {esc(rec.get("title", ""))}</h4>'
            f'<div>{esc(rec.get("action", ""))}</div>'
            f'<div class="why"><b>Why:</b> {esc(rec.get("why", ""))}</div></div>',
            unsafe_allow_html=True,
        )
    cautions = [c for c in ans.get("cautions", []) if c]
    if cautions:
        st.markdown('<div class="caution"><b>⚠️ Be careful</b><br>' + "<br>".join("• " + esc(c) for c in cautions) + "</div>",
                    unsafe_allow_html=True)
    if ans.get("uncertainty"):
        st.caption(f"🤔 What the AI was not sure about: {ans['uncertainty']}")
    if ans.get("local_help"):
        st.success(f"📞 Local help: {ans['local_help']}")


def answer_as_text(ans):
    lines = [f"Summary: {ans.get('summary', '')}", ""]
    for i, rec in enumerate(ans.get("recommendations", []), 1):
        lines += [f"{i}. {rec.get('title', '')}", f"   Action: {rec.get('action', '')}", f"   Why: {rec.get('why', '')}"]
    if ans.get("cautions"):
        lines += ["", "Cautions:"] + [f"- {c}" for c in ans["cautions"]]
    if ans.get("local_help"):
        lines += ["", f"Local help: {ans['local_help']}"]
    return "\n".join(lines)


def save_feedback(row):
    st.session_state.feedback.append(row)
    try:  # also keep a CSV log (on Streamlit Cloud this resets when the app restarts)
        pd.DataFrame([row]).to_csv(FEEDBACK_FILE, mode="a", header=not os.path.exists(FEEDBACK_FILE), index=False)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Sidebar: model settings + live usage monitor
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Model settings")
    models = []
    if API_KEY and genai:
        try:
            models = available_models(API_KEY)
        except Exception as err:
            st.error(f"Could not reach Gemini: {err}")
    if models:
        model_name = st.selectbox("Gemini model", models, index=0,
                                  help="Gemini 1.5 is retired, so the newest available Flash model is used.")
    else:
        model_name = MODEL_PREFERENCE[0]
        st.warning("No API key found, so the app runs in **demo mode** with saved answers. "
                   "Add GEMINI_API_KEY in Streamlit secrets to go live.")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1,
                            help="Low = steady, factual advice. High = more varied wording, more risk of mistakes.")
    max_tokens = st.slider("Max output tokens", 256, 4096, 2048, 128,
                           help="Caps the answer length. Newer models also spend some tokens thinking, so keep this above 1,000.")

    monitor = st.container()  # filled at the end of the run, so counts include this question


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """<div class="hero"><h1>🌱 AgroNova Smart Farming Assistant</h1>
    <p>Tell us where you farm, what you grow and what you need. Get short, local advice with a reason for every step,
    powered by Google Gemini.</p></div>""",
    unsafe_allow_html=True,
)

tab_ask, tab_insights, tab_about = st.tabs(["💬 Ask the assistant", "📈 Feedback & monitoring", "ℹ️ How it works"])

# ---------------------------------------------------------------------------
# Tab 1: Ask
# ---------------------------------------------------------------------------
with tab_ask:
    st.markdown("**Try an example:**")
    ex_cols = st.columns(len(EXAMPLES))
    for col, (label, ex) in zip(ex_cols, EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state.form = ex
            for k, v in ex.items():
                st.session_state[f"in_{k}"] = v
            st.rerun()

    with st.form("ask_form"):
        a, b = st.columns(2)
        country = a.selectbox("🌍 Country", COUNTRIES, key="in_country")
        region = b.text_input("📍 District / region", placeholder="e.g. Ejura, Ashanti Region", key="in_region")
        a, b, c = st.columns(3)
        feature = a.selectbox("🧭 What do you need?", list(FEATURES), key="in_feature")
        crop = b.text_input("🌿 Crop", placeholder="e.g. Maize", key="in_crop")
        stage = c.selectbox("🌱 Crop stage", STAGES, key="in_stage")
        a, b, c = st.columns(3)
        month = a.selectbox("📅 Month you will act in", MONTHS, index=dt.date.today().month - 1, key="in_month")
        farm_size = b.selectbox("🚜 Farm size", FARM_SIZES, key="in_farm_size")
        language = c.selectbox("🗣️ Answer language", LANGUAGES, key="in_language")
        prefs = st.multiselect("🧺 Farming preferences", PREFERENCES, key="in_prefs")
        question = st.text_area("❓ Your question (optional)", height=90, key="in_question",
                                placeholder="Describe what you see or what you want to decide.")
        submitted = st.form_submit_button("Get advice 🌾", type="primary", use_container_width=True)

    if submitted:
        if not region.strip() or not crop.strip():
            st.warning("Please add your district/region and crop so the advice fits your farm.")
        else:
            data = dict(country=country, region=region.strip(), feature=feature, crop=crop.strip(),
                        stage=stage, prefs=prefs, language=language, question=question.strip(),
                        month=month, farm_size=farm_size)
            prompt = build_prompt(data)
            answer, mode, seconds, tokens = None, "live", 0.0, None
            if API_KEY and genai and models:
                with st.spinner("Asking Gemini…"):
                    try:
                        text, seconds, tokens = ask_gemini(prompt, model_name, temperature, max_tokens)
                        answer = parse_json(text) if text else None
                        if not answer:
                            st.error("Gemini's reply was empty or cut off. Try raising **Max output tokens** in the sidebar.")
                    except Exception as err:
                        st.error(f"Gemini request failed: {err}")
            else:
                samples = load_samples()
                match = next((s for s in samples.values() if s["country"] == country and s["feature"] == feature), None)
                match = match or (next(iter(samples.values())) if samples else None)
                if match:
                    answer, mode = match["answer"], "demo"
                else:
                    st.error("No API key and no saved samples found.")
            if answer:
                st.session_state.last = dict(data=data, answer=answer, mode=mode, prompt=prompt, model=model_name)
                st.session_state.history.append(dict(
                    time=dt.datetime.now().strftime("%H:%M:%S"), country=country, feature=feature.split(" ", 1)[1],
                    crop=data["crop"], language=language, mode=mode, model=model_name if mode == "live" else "saved sample",
                    temperature=temperature, seconds=round(seconds, 2), tokens=tokens))

    last = st.session_state.last
    if last:
        d = last["data"]
        st.markdown("---")
        st.markdown(f"### Advice for {esc(d['crop'])} in {esc(d['region'])}, {esc(d['country'])}")
        st.markdown("".join(f'<span class="pill">{esc(p)}</span>' for p in
                            [d["feature"], d["stage"], d.get("month", ""), d.get("farm_size", ""), d["language"], *d["prefs"]]),
                    unsafe_allow_html=True)
        render_answer(last["answer"], demo=last["mode"] == "demo")
        st.download_button("⬇️ Download this advice", answer_as_text(last["answer"]),
                           file_name="agronova_advice.txt", use_container_width=False)
        with st.expander("🔍 See the prompt sent to Gemini"):
            st.code(last["prompt"], language="text")

        st.markdown("#### Was this advice useful? Rate it with our quality checklist")
        with st.form("feedback_form", clear_on_submit=True):
            checks = {item: st.checkbox(item) for item in CHECKLIST}
            rating = st.slider("Overall usefulness", 1, 5, 4)
            comment = st.text_input("Comment (optional)")
            if st.form_submit_button("Submit feedback"):
                save_feedback(dict(time=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), country=d["country"],
                                   feature=d["feature"].split(" ", 1)[1], rating=rating, comment=comment,
                                   **{item: checks[item] for item in CHECKLIST}))
                st.success("Thank you! Your feedback helps us improve the assistant.")

# ---------------------------------------------------------------------------
# Tab 2: Feedback & monitoring
# ---------------------------------------------------------------------------
with tab_insights:
    st.markdown("#### Usage this session")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3))
            hist_df["country"].value_counts().plot.barh(ax=ax, color="#6F9460")
            ax.set_xlabel("Questions"); ax.set_ylabel(""); ax.set_title("Questions by country")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            fig.tight_layout(); st.pyplot(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3))
            hist_df["feature"].value_counts().plot.barh(ax=ax, color="#D9825B")
            ax.set_xlabel("Questions"); ax.set_ylabel(""); ax.set_title("Questions by feature")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            fig.tight_layout(); st.pyplot(fig)
    else:
        st.caption("Ask a question to see usage here.")

    st.markdown("#### Feedback checklist results")
    if st.session_state.feedback:
        fb = pd.DataFrame(st.session_state.feedback)
        st.dataframe(fb, use_container_width=True, hide_index=True)
        rates = fb[CHECKLIST].mean().mul(100).round(0)
        fig, ax = plt.subplots(figsize=(7, 3))
        rates.plot.barh(ax=ax, color="#1F3D2B")
        ax.set_xlim(0, 100); ax.set_xlabel("% of answers that passed"); ax.set_title("Checklist pass rate")
        fig.tight_layout(); st.pyplot(fig)
        st.download_button("⬇️ Download feedback (CSV)", fb.to_csv(index=False), "feedback_log.csv")
    else:
        st.caption("No feedback yet. Rate an answer on the first tab.")

# ---------------------------------------------------------------------------
# Tab 3: About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
#### How the assistant works
1. **You describe your farm**: country, district, crop, crop stage, preferences and language.
2. **The app builds a structured prompt**: role, location, season, crop stage, limits, output format and safety rules.
3. **Gemini answers in JSON** (`response_mime_type="application/json"`), so every reply has the same parts.
4. **The app formats it**: a summary, 3 to 5 numbered actions each with a **why**, cautions, and who to call locally.
5. **You rate it** with the 5-point quality checklist, and the usage monitor tracks questions, speed and feedback.

#### Settings
- **Temperature 0.3** keeps advice steady and factual (higher values gave more varied but less reliable answers in testing).
- **Max output tokens 2,048** leaves room for a full answer; very low limits cut replies off.

#### Safety
The assistant gives general guidance, not a guarantee. Always check pesticide labels and local rules,
and confirm with your local extension officer before spending money.
        """
    )

# ---------------------------------------------------------------------------
# Sidebar usage monitor (drawn last so it includes the question just asked)
# ---------------------------------------------------------------------------
with monitor:
    st.markdown("### 📊 Usage monitor")
    hist = st.session_state.history
    c1, c2 = st.columns(2)
    c1.metric("Questions", len(hist))
    c2.metric("Feedback", len(st.session_state.feedback))
    live = [h for h in hist if h["mode"] == "live"]
    if live:
        st.metric("Avg response time", f"{sum(h['seconds'] for h in live) / len(live):.1f} s")
    if st.session_state.feedback:
        avg = sum(f["rating"] for f in st.session_state.feedback) / len(st.session_state.feedback)
        st.metric("Avg rating", f"{avg:.1f} / 5")
    st.caption("Counts are for this browser session. Feedback is also written to feedback_log.csv.")
