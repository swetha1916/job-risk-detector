# imports
import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

path = "fake_job_postings.csv"
df = pd.read_csv(path)
print(df.head())

# target
y = df["fraudulent"].astype(int)
X = df.drop(columns=["fraudulent"])

# defining columns
text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
cat_cols  = ["location", "department", "salary_range", "employment_type",
             "required_experience", "required_education", "industry", "function"]
bin_cols  = ["telecommuting", "has_company_logo", "has_questions"]

# Fill NAs 
for c in text_cols + cat_cols:
    X[c] = X[c].fillna("")
for c in bin_cols:
    X[c] = X[c].fillna(0).astype(int)

# Combine text into one column for NLP
X["all_text"] = (
    X["title"] + " " +
    X["company_profile"] + " " +
    X["description"] + " " +
    X["requirements"] + " " +
    X["benefits"]
)

X = X.drop(columns=text_cols)  # keep only all_text for NLP portion

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer(
    transformers=[
        ("text", TfidfVectorizer(
            max_features=80_000,
            ngram_range=(1, 2),
            min_df=2
        ), "all_text"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("bin", StandardScaler(), bin_cols),
    ],
    remainder="drop",
    sparse_threshold=0.3
)

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",  # helps if fake class is rarer - imbalanced
    n_jobs=None
)

clf = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

clf.fit(X_train, y_train)

# Probabilities + metrics
proba = clf.predict_proba(X_test)[:, 1]
pred  = (proba >= 0.5).astype(int)

print("ROC-AUC:", roc_auc_score(y_test, proba))
print("PR-AUC :", average_precision_score(y_test, proba))
print(classification_report(y_test, pred, digits=4))


# CREATING RISK TIERS
def risk_tier(p):
    if p >= 0.85: return "Very High"
    if p >= 0.70: return "High"
    if p >= 0.45: return "Medium"
    return "Low"

tiers = [risk_tier(p) for p in proba[:20]]
list(zip(proba[:20].round(3), tiers))[:10]


# SHOW TOP WEIGHTED TFIDF TERMS
prep = clf.named_steps["prep"]
lr   = clf.named_steps["model"]

feature_names = prep.get_feature_names_out()
weights = lr.coef_[0]

top_pos_idx = np.argsort(weights)[-25:][::-1]   
top_neg_idx = np.argsort(weights)[:25]          

print("Top fraud-indicative features:")
for i in top_pos_idx:
    print(f"{feature_names[i]}: {weights[i]:.3f}")

print("\nTop legit-indicative features:")
for i in top_neg_idx:
    print(f"{feature_names[i]}: {weights[i]:.3f}")


# LINEAR SVM 
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

svm = LinearSVC(
    class_weight="balanced",
    max_iter=10000,
    dual=False
)

svm_cal = CalibratedClassifierCV(svm, cv=3)

clf_svm = Pipeline([
    ("prep", preprocess),
    ("model", svm_cal)
])
clf_svm.fit(X_train, y_train)

proba_svm = clf_svm.predict_proba(X_test)[:, 1]
print("PR-AUC:", average_precision_score(y_test, proba_svm))


# for STREAMLIT APP

import joblib

joblib.dump(clf, "fake_job_risk_model.joblib")
print("Saved model to fake_job_risk_model.joblib")

clf = joblib.load("fake_job_risk_model.joblib")
st.title("Fake Job Posting Risk Detector")

title = st.text_input("Title")
company_profile = st.text_area("Company profile")
description = st.text_area("Description")
requirements = st.text_area("Requirements")
benefits = st.text_area("Benefits")

location = st.text_input("Location (e.g., US, NY, New York)")
department = st.text_input("Department")
salary_range = st.text_input("Salary range")
employment_type = st.selectbox("Employment type", ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"])
required_experience = st.text_input("Required experience")
required_education = st.text_input("Required education")
industry = st.text_input("Industry")
function = st.text_input("Function")

telecommuting = st.checkbox("Telecommuting?")
has_company_logo = st.checkbox("Has company logo?")
has_questions = st.checkbox("Has questions?")

if st.button("Predict risk"):
    x = pd.DataFrame([{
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
        "all_text": f"{title} {company_profile} {description} {requirements} {benefits}"
    }])

    p = clf.predict_proba(x)[0, 1]
    st.metric("Fraud risk", f"{p:.2%}")


    