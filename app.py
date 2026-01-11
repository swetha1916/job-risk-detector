# app.py

# imports
import re
import joblib
import pandas as pd
import streamlit as st

import json
import google.generativeai as genai

# -----------------------------------------------------------------------------------------------------
# gemini helper functions
def get_gemini_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        return None


def load_gemini_model():
    key = get_gemini_key()
    if not key:
        return None
    genai.configure(api_key=key)
    return genai.GenerativeModel("gemini-flash-latest")


def build_red_flags_from_inputs(user_inputs: dict) -> list[str]:
    flags = []
    text_blob = " ".join([str(v) for v in user_inputs.values() if v]).lower()

    suspicious_keywords = [
        "wire transfer", "gift card", "bitcoin", "crypto", "pay a fee", "upfront",
        "kindly", "urgent", "immediately", "limited time", "no interview",
        "training fee", "send your ssn", "social insurance", "sin", "passport",
        "telegram", "whatsapp", "signal", "cashapp", "zelle"
    ]
    for kw in suspicious_keywords:
        if kw in text_blob:
            flags.append(f'Contains suspicious phrase: "{kw}"')

    # Examples of structured heuristics (edit as you like)
    comp = str(user_inputs.get("salary_range", "")).lower()
    if comp and any(x in comp for x in ["per day", "daily"]) and any(x in comp for x in ["1000", "2000", "5000"]):
        flags.append("Compensation looks unusually high / unrealistic (heuristic check)")

    contact_blob = " ".join([
    str(user_inputs.get("description", "")),
    str(user_inputs.get("requirements", "")),
    str(user_inputs.get("benefits", "")),
    ]).lower()

    if any(dom in contact_blob for dom in ["gmail.com", "outlook.com", "yahoo.com", "hotmail.com", "proton.me", "protonmail.com"]):
        flags.append("Mentions a free email domain (heuristic check)")

    return flags[:8]  # to keep it short


st.set_page_config(page_title="Fake Job Posting Risk Detector", layout="centered")

MODEL_PATH = "fake_job_risk_model.joblib"

def gemini_explain(
    gemini_model,
    risk_prob: float,
    tier_label: str,
    user_inputs: dict,
    red_flags: list[str]
) -> str:
    """
    Gemini is NOT asked to detect scams.
    It only explains the model result + provides safe next steps.
    """
    if gemini_model is None:
        return "Gemini is not configured (missing API key). Add GEMINI_API_KEY to secrets or environment."

    # Keep prompt bounded and auditable
    payload = {
        "risk_probability": round(float(risk_prob), 4),
        "risk_tier": tier_label,
        "detected_signals": red_flags,
        "user_provided_fields": {k: (v[:1200] if isinstance(v, str) else v) for k, v in user_inputs.items()}
    }

    system_instructions = """
You are a helper that EXPLAINS a model's result. You must NOT re-evaluate or override the risk score.
Rules:
- Do not claim certainty. Use cautious language (e.g., "may indicate", "can be a red flag").
- Only reference the provided signals and user fields. If something isn't provided, don't invent it.
- Output format:
  1) One-sentence summary
  2) 3–6 bullet points tying the signals to why the tier is what it is
  3) 3–5 practical safety steps (general, non-alarmist)
  4) A short disclaimer: "This is not definitive. Consider verifying independently."
"""

    prompt = f"{system_instructions}\n\nHere is the JSON input:\n{json.dumps(payload, ensure_ascii=False)}"

    resp = gemini_model.generate_content(prompt)
    return (resp.text or "").strip()


# dropdown options 
EMPLOYMENT_TYPE_OPTIONS = [
    "", "Full-time", "Part-time", "Contract", "Temporary", "Other",
]

REQUIRED_EXPERIENCE_OPTIONS = [
    "", "Not Applicable", "Internship", "Entry level", "Associate",
    "Mid-Senior level", "Director", "Executive"
]

REQUIRED_EDUCATION_OPTIONS = [
    "", "Unspecified", "High School or equivalent", "Some College Coursework Completed",
    "Associate Degree", "Bachelor's Degree", "Master's Degree", "Doctorate",
    "Professional", "Vocational", "Certification", "Other", "Some High School Coursework",
]


INDUSTRY_OPTIONS = [
    "", "Information Technology and Services", "Computer Software", "Financial Services",
    "Marketing and Advertising", "Staffing and Recruiting", "Hospital & Health Care",
    "Education Management", "Retail", "Construction", "Other"
]

FUNCTION_OPTIONS = [
    "", "Engineering", "Information Technology", "Sales", "Marketing", "Customer Service",
    "Administrative", "Human Resources", "Finance", "Operations", "Other"
]


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


clf = load_model(MODEL_PATH)


# helper functions
def risk_tier(p: float):
    if p >= 0.85:
        return "Very High", "🔴", "error"
    if p >= 0.70:
        return "High", "🟠", "warning"
    if p >= 0.45:
        return "Medium", "🟡", "info"
    return "Low", "🟢", "success"


def recommended_actions(label: str):
    base = [
        "Verify the company on an official website (not just a LinkedIn page).",
        "Confirm the recruiter’s email domain matches the real company domain.",
        "Never pay fees for training/equipment/background checks.",
        "Be cautious about sharing sensitive personal info early (SIN/SSN, banking details, scans of ID).",
    ]
    if label in {"Very High", "High"}:
        return [
            "Do **not** proceed with any payments or off-platform messaging.",
            "Ask for a formal interview process and a verifiable company contact.",
            "Cross-check the job on the company’s official careers page.",
            "If suspicious, report the listing on the platform.",
            *base,
        ]
    if label == "Medium":
        return [
            "Proceed carefully: verify details before applying or sharing info.",
            "Look for consistency: company site, role details, interview process, contact domain.",
            *base,
        ]
    return [
        "Low risk doesn’t mean zero risk — still do basic verification.",
        *base,
    ]


def _find_all(pattern: str, text: str):
    return re.findall(pattern, text, flags=re.IGNORECASE)

def md_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
         .replace("`", "\\`")
         .replace("*", "\\*")
         .replace("_", "\\_")
    )


def detect_signals(all_text: str, salary_range: str = ""):
    text = (all_text or "").strip()
    sal = (salary_range or "").strip()
    combined = f"{text}\n{sal}"

    signals = []

    patterns = [
        (
            "Off-platform contact (Telegram/WhatsApp/Signal)",
            r"\b(telegram|whatsapp|signal|wechat|kik)\b",
        ),
        (
            "Personal email contact (gmail/yahoo/outlook)",
            r"\b(gmail\.com|yahoo\.com|outlook\.com|hotmail\.com|proton\.me|protonmail\.com)\b",
        ),
        (
            "Upfront payment / fees / gift cards / crypto",
            r"\b(fee|fees|pay\s*upfront|up-front|deposit|gift\s*card|crypto|bitcoin|usdt|wire\s*transfer|western\s*union)\b",
        ),
        (
            "Urgency / pressure language",
            r"\b(urgent|immediate|hiring\s*now|start\s*today|limited\s*time|act\s*fast|asap)\b",
        ),
        (
            "Unrealistic pay cues (very high hourly pay or weekly pay)",
            r"(\$\s*\d{2,3}\s*/\s*hr|\$\s*\d{2,3}\s*per\s*hour|\$\s*\d{3,5}\s*/\s*week|\$\s*\d{3,5}\s*per\s*week)",
        ),
        (
            "Vague / no-experience-needed claims",
            r"\b(no\s*experience\s*required|no\s*exp\s*needed|anyone\s*can\s*apply|easy\s*money|work\s*from\s*home\s*and\s*earn)\b",
        ),
        (
            "Request for sensitive info early",
            r"\b(sin\s*number|social\s*security|ssn|bank\s*account|routing\s*number|driver'?s\s*license|passport|credit\s*card)\b",
        ),
    ]

    for name, pat in patterns:
        hits = _find_all(pat, combined)
        if hits:
            uniq = []
            for h in hits:
                h_str = h if isinstance(h, str) else "".join(h)
                if h_str.lower() not in [u.lower() for u in uniq]:
                    uniq.append(h_str)
                if len(uniq) >= 3:
                    break
            signals.append({"signal": name, "evidence": uniq})

    if len(text) < 300:
        signals.append(
            {
                "signal": "Very short / low-detail posting",
                "evidence": [f"Only {len(text)} characters of text detected"],
            }
        )

    return signals


def build_feature_row(
    title: str,
    description: str,
    requirements: str,
    benefits: str,
    location: str,
    department: str,
    salary_range: str,
    employment_type: str,
    required_experience: str,
    required_education: str,
    industry: str,
    function: str,
    telecommuting: bool,
    has_company_logo: bool,
    has_questions: bool,
):
    all_text = f"{title} {description} {requirements} {benefits}".strip()
    return pd.DataFrame(
        [
            {
                "all_text": all_text,
                "location": location or "",
                "department": department or "",
                "salary_range": salary_range or "",
                "employment_type": employment_type or "",
                "required_experience": required_experience or "",
                "required_education": required_education or "",
                "industry": industry or "",
                "function": function or "",
                "telecommuting": int(bool(telecommuting)),
                "has_company_logo": int(bool(has_company_logo)),
                "has_questions": int(bool(has_questions)),
            }
        ]
    )

# actual UI
st.title("Fake Job Posting Risk Detector")
st.caption(
    "Analyze job postings using an ML model trained on known scam and legitimate listings. "
    "This tool returns a risk estimate and highlights common scam signals to help you decide what to do next."
)

with st.expander("How to use (10 seconds)"):
    st.markdown(
        "- Paste the **Title + Description** (requirements/benefits optional)\n"
        "- Click **Analyze risk**\n"
        "- Use the **Signals detected** + **Recommended actions** to make a decision"
    )

st.divider()

# inputs
st.subheader("Job posting text")

colA, colB = st.columns([1, 1], vertical_alignment="top")

with colA:
    title = st.text_input("Job title", "")
    description = st.text_area("Job description", "", height=220)

with colB:
    requirements = st.text_area("Requirements (optional)", "", height=150)
    benefits = st.text_area("Benefits (optional)", "", height=150)

st.subheader("Company & role details (optional)")
c1, c2 = st.columns(2)

with c1:
    location = st.text_input("Location", "")
    employment_type = st.selectbox("Employment type", EMPLOYMENT_TYPE_OPTIONS)
    required_experience = st.selectbox("Required experience", REQUIRED_EXPERIENCE_OPTIONS)
    industry = st.selectbox("Industry", INDUSTRY_OPTIONS)

with c2:
    department = st.text_input("Department", "")
    salary_range = st.text_input("Salary range", "")
    required_education = st.selectbox("Required education", REQUIRED_EDUCATION_OPTIONS)
    function = st.selectbox("Function", FUNCTION_OPTIONS)


st.subheader("Flags (optional)")
f1, f2, f3 = st.columns(3)
with f1:
    telecommuting = st.checkbox("Telecommuting?")
with f2:
    has_company_logo = st.checkbox("Has company logo?")
with f3:
    has_questions = st.checkbox("Has screening questions?")

st.divider()

# Predict
analyze = st.button("Analyze risk", type="primary")

if analyze:
    X = build_feature_row(
        title=title,
        description=description,
        requirements=requirements,
        benefits=benefits,
        location=location,
        department=department,
        salary_range=salary_range,
        employment_type=employment_type,
        required_experience=required_experience,
        required_education=required_education,
        industry=industry,
        function=function,
        telecommuting=telecommuting,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
    )

    all_text = X.loc[0, "all_text"].strip()
    structured_any = any(
        [
            location.strip(),
            department.strip(),
            salary_range.strip(),
            employment_type.strip(),
            required_experience.strip(),
            required_education.strip(),
            industry.strip(),
            function.strip(),
        ]
    )

    if not all_text and not structured_any:
        st.warning("Please enter at least a **title/description** (or some structured info).")
        st.stop()

    try:
        p = float(clf.predict_proba(X)[0, 1])
    except Exception as e:
        st.error("Prediction failed. Check that your model file and feature columns match.")
        st.code(str(e))
        st.stop()

    label, emoji, status = risk_tier(p)

    # Gemini explanation section 
    gemini_model = load_gemini_model()

    user_inputs = {
        "title": title,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "location": location,
        "department": department,
        "salary_range": salary_range,
        "employment_type": employment_type,
        "required_experience": required_experience,
        "required_education": required_education,
        "industry": industry,
        "function": function,
        "telecommuting": int(telecommuting),
        "has_company_logo": int(has_company_logo),
        "has_questions": int(has_questions),
    }

    red_flags = build_red_flags_from_inputs(user_inputs)

    sigs = detect_signals(all_text=all_text, salary_range=salary_range)
    signal_summaries = [
        f"{s['signal']}: {', '.join(map(str, s.get('evidence', [])))}"
        for s in sigs
    ][:8]

    combined_signals = (red_flags + signal_summaries)[:10]

    # print risk score
    r1, r2 = st.columns([1, 1], vertical_alignment="center")
    with r1:
        st.metric("Fraud risk", f"{p:.1%}")
    with r2:
        # Use st.<status>() dynamically
        getattr(st, status)(f"{emoji} *{label} risk*")

    st.markdown("### Gemini explanation")
    with st.spinner("Generating explanation..."):
        explanation = gemini_explain(
            gemini_model=gemini_model,
            risk_prob=p,
            tier_label=label,
            user_inputs=user_inputs,
            red_flags=combined_signals,
        )

    st.write(explanation)

    # so that nothing else renders
    st.stop()

    



