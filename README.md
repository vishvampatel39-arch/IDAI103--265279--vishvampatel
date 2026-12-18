# 🌱 AgroNova Smart Farming Assistant

A Streamlit web app that gives farmers short, local, trustworthy advice powered by **Google Gemini**. The farmer enters a country, district, crop, crop stage, month, farm size, preferences and language. The app sends a structured prompt to Gemini and shows the answer as clear numbered actions, each with a **why**.

**Live app:** `https://YOUR-APP-NAME.streamlit.app` ← *replace with your Streamlit Cloud link*

Built for **FA-2: Web App Building, API Integration, Deployment**, as the follow-on to the FA-1 storyboard. AgroNova will pilot it with farmers in **India, Ghana and Canada**.

---

## Features

| Feature | What it does |
|---|---|
| 🌾 Crop recommendation | Suitable crops with planting window and water need |
| 🐛 Pest & disease help | Likely cause from symptoms, organic or low-cost steps first |
| 🌦️ Weather-based actions | Day-by-day actions for frost, heat or rain |
| 🧪 Soil & fertilizer advice | Soil fixes and nutrient plans |
| ♻️ Sustainable farming tips | Water saving, composting, natural pest control |
| 🗣️ 11 answer languages | English, Hindi, Marathi, Tamil, Telugu, Gujarati, French, Twi, Spanish, Swahili, Italian |
| ✅ Feedback checklist | Farmers rate every answer on 5 quality checks plus a 1 to 5 score |
| 📊 Usage monitoring | Questions, response time, feedback, charts by country and feature, CSV export |
| 🧭 Guided 3-step form | Farm → crop → need, with tap-to-pick tools and preferences, plus one-tap example questions |
| ⏳ Live progress | Shows each step while Gemini works (context, asking Gemini, formatting) |
| 👍 Quick rating | Thumbs up/down under every answer, plus the detailed checklist |
| 📱 Mobile-friendly | Layout stacks into one column on phones |
| 🔍 Transparency | "See the exact prompt sent to Gemini" on every answer |
| ⬇️ Download | Save the advice as a text file |

## How it works

1. **Input:** the farmer fills in a short form, or taps an example (India, Ghana or Canada).
2. **Prompt:** `build_prompt()` adds a role, the farm context, the task and 8 rules: region fit, official guidance first, 3 to 5 actions with a why, organic-only respected, simple words, admit uncertainty, answer language, local contact.
3. **Gemini API:** `google-generativeai` with `temperature=0.3`, `max_output_tokens=2048` and `response_mime_type="application/json"`, so every reply has the same structure.
4. **Formatting:** the JSON becomes a summary card, numbered action cards with a **Why**, a caution box, an "AI was not sure about" note and a local-help line.
5. **Feedback and monitoring:** the checklist results and usage are shown on the second tab.

> **Model note:** the brief names Gemini 1.5, which Google has retired. The app lists the Flash models your key can use and picks the newest automatically (for example `gemini-2.5-flash`). You can change it in the sidebar.

## Screenshots

| Home: 3-step form and example questions | Formatted answer with a "why" for every step |
|---|---|
| ![Home](docs/screenshots/01_home_desktop.png) | ![Answer](docs/screenshots/02_formatted_answer.png) |

| Cautions, uncertainty and local expert | Feedback and usage monitoring |
|---|---|
| ![Details](docs/screenshots/03_answer_details.png) | ![Monitoring](docs/screenshots/04_feedback_usage.png) |

| Mobile: home | Mobile: answer |
|---|---|
| ![Mobile home](docs/screenshots/05_mobile_home.png) | ![Mobile answer](docs/screenshots/06_mobile_answer.png) |

*These screenshots were taken in demo mode, which shows saved real Gemini answers when no API key is set.*

## Validation summary

We tested 6 questions from India, Ghana and Canada, asking each one three ways:
- as a plain question (baseline),
- with the app's first prompt (v1),
- with an improved prompt (v2), for the 3 tests where v1 failed a check.

We compared each answer with official sources (ICAR/KVK, ICAR-CICR, Ghana MoFA, CRIG, Canola Council of Canada, OMAFRA) and scored it with the feedback checklist.

| | Average checklist score |
|---|---|
| Baseline (plain question) | 2.2 / 5 |
| Prompt v1 | 4.2 / 5 |
| Prompt v2 (3 re-tested cases) | 5.0 / 5 |

**Key fixes:**
- an organic-only rule,
- "follow official guidance",
- month and farm-size inputs,
- crop and province-aware local contacts,
- JSON mode plus a repair fallback for broken replies.

Full details: [docs/VALIDATION.md](docs/VALIDATION.md) · Formatted outputs (5 FA-1 prompts plus 6 validation prompts): [docs/FORMATTED_OUTPUTS.md](docs/FORMATTED_OUTPUTS.md) · Checklist: [docs/FEEDBACK_CHECKLIST.md](docs/FEEDBACK_CHECKLIST.md)

## Cross-device testing

| Device / browser | Screen | Result |
|---|---|---|
| Desktop, Chromium (headless test) | 1400 × 1250 | ✅ Inputs, answer cards, feedback, charts |
| Mobile, iPhone-size Chromium | 390 × 844 | ✅ Hero, form and answer cards stack in one column |
| *Your laptop, Chrome or Edge* | | *☐ fill in after deployment* |
| *Your phone, Safari or Chrome* | | *☐ fill in after deployment* |
| *Second phone or tablet* | | *☐ fill in after deployment* |

## Run locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your Gemini API key
streamlit run app.py
```

Without a key the app still opens in **demo mode** and shows saved validation answers.

## Deploy on Streamlit Cloud

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, then choose the repo, branch `main` and file `app.py`.
3. Under **Advanced settings → Secrets**, paste `GEMINI_API_KEY = "your-key"`.
4. Click **Deploy** and copy the public `.streamlit.app` URL into the top of this README.

## Files

```
app.py                       Streamlit app (inputs, prompt, Gemini call, formatting, feedback, monitoring)
requirements.txt             streamlit, google-generativeai, requests, pandas, matplotlib
samples.json                 Real Gemini answers from validation (used in demo mode)
.streamlit/config.toml       Theme
.streamlit/secrets.toml.example   Template for the API key (real key never committed)
docs/VALIDATION.md           Validation tests, source checks, optimizations
docs/FORMATTED_OUTPUTS.md    11 formatted Gemini outputs with reasons (5 from FA-1, 6 from validation)
docs/FEEDBACK_CHECKLIST.md   The 5-point checklist
docs/screenshots/            App screenshots
```

## Safety

The assistant gives general guidance. Farmers should always read pesticide labels, follow local rules, and confirm with their extension officer (KVK, MoFA, COCOBOD, provincial ministry) before spending money.


streamlit link **https://share.streamlit.io/?utm_source=streamlit&utm_medium=referral&utm_campaign=main&utm_content=-ss-streamlit-io-topright**

