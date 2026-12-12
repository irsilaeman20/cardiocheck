"""
CardioCheck: Heart Disease Risk Screening Assistant  -  Step 6 (User Interface)
Run:  python -m streamlit run app.py      (run train_models.py first)
Theme: .streamlit/config.toml (keep the .streamlit folder next to this file)
"""
import json
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.patches import Wedge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

# ------------------------------------------------------------------ settings
AUTHOR = "Irsila Eman"
REG_NO = "B24F0449AI072"
CLASS_NAME = "BS AI F24 Red"

NAVY, TEAL, RED, GREEN, AMBER, GREY = "#14213D", "#0E7C86", "#C0392B", "#1E8E5A", "#E0A100", "#9AA5B8"

st.set_page_config(page_title="CardioCheck | Heart Disease Risk Screening",
                   page_icon="❤️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(f"""
<style>
  html, body, [class*="css"], .stApp {{font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;}}
  .block-container {{padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1280px;}}
  footer {{display: none !important;}}   /* the Deploy button and menu are intentionally left visible */
  [data-testid="stSidebar"] {{border-right: 1px solid #E3E8F0;}}

  /* hero */
  .hero {{background: linear-gradient(115deg, {NAVY} 0%, #1B3A5C 50%, {TEAL} 120%);
          border-radius: 20px; padding: 28px 34px 22px 34px; color: #fff; margin-bottom: 14px;
          box-shadow: 0 10px 28px rgba(20,33,61,.22);}}
  .hero .top {{display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;}}
  .hero h1 {{margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: .3px; color: #fff;}}
  .hero .sub {{margin: 4px 0 0 0; font-size: 1.02rem; opacity: .9; color: #fff;}}
  .badge {{background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.3); padding: 4px 14px;
           border-radius: 999px; font-size: .78rem; letter-spacing: .6px; color: #fff;}}
  .stats {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 18px;}}
  .stat {{background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.2); border-radius: 12px;
          padding: 10px 14px;}}
  .stat .n {{font-size: 1.45rem; font-weight: 800; line-height: 1.15; color: #fff;}}
  .stat .t {{font-size: .72rem; text-transform: uppercase; letter-spacing: 1.2px; opacity: .8; color: #fff;}}

  .disclaimer {{background: #FFF7E0; border: 1px solid #F0D58A; border-left: 6px solid {AMBER};
                border-radius: 10px; padding: 10px 16px; font-size: .95rem; margin-bottom: 8px; color: #5A4300;}}

  /* generic cards */
  .card {{background: #fff; border: 1px solid #E3E8F0; border-radius: 16px; padding: 18px 22px; color: {NAVY};
          box-shadow: 0 1px 3px rgba(20,33,61,.06), 0 8px 22px rgba(20,33,61,.05);}}
  .card h4 {{margin: 0 0 10px 0; font-size: 1.02rem; color: {NAVY};}}
  .card ul {{margin: 0; padding-left: 18px; line-height: 1.75; font-size: .93rem;}}
  div[data-testid="stVerticalBlockBorderWrapper"] {{background: #fff; border-radius: 16px !important;
          border: 1px solid #E3E8F0 !important; box-shadow: 0 1px 3px rgba(20,33,61,.06), 0 8px 22px rgba(20,33,61,.05);}}

  .sec {{font-size: 1.08rem; font-weight: 700; color: {NAVY}; border-left: 5px solid {TEAL};
         padding-left: 10px; margin: 18px 0 10px 0;}}

  /* result */
  .result {{border-radius: 18px; padding: 22px 26px; color: {NAVY};
            box-shadow: 0 1px 3px rgba(20,33,61,.06), 0 8px 22px rgba(20,33,61,.07);}}
  .result.low  {{background: linear-gradient(135deg, #E8F6EF, #FFFFFF); border: 1px solid #BFE3D0; border-left: 9px solid {GREEN};}}
  .result.high {{background: linear-gradient(135deg, #FCEBE9, #FFFFFF); border: 1px solid #F0C3BD; border-left: 9px solid {RED};}}
  .result .label {{font-size: .75rem; letter-spacing: 1.8px; text-transform: uppercase; color: #6B7A99;}}
  .result .verdict {{font-size: 2.5rem; font-weight: 800; line-height: 1.15;}}
  .result.low .verdict {{color: {GREEN};}}  .result.high .verdict {{color: {RED};}}
  .result .prob {{font-size: 1.05rem; margin-top: 2px;}}  .result .prob b {{font-size: 1.8rem;}}
  .result .pct {{font-size: .88rem; color: #6B7A99; margin-top: 6px;}}

  .kpi {{background: #fff; border: 1px solid #E3E8F0; border-radius: 14px; padding: 14px 10px; text-align: center;
         box-shadow: 0 1px 3px rgba(20,33,61,.06), 0 6px 16px rgba(20,33,61,.04);}}
  .kpi .v {{font-size: 1.75rem; font-weight: 800; color: {TEAL}; line-height: 1.2;}}
  .kpi .l {{font-size: .72rem; text-transform: uppercase; letter-spacing: 1.2px; color: #6B7A99;}}

  table.sum {{width: 100%; border-collapse: collapse; font-size: .92rem; color: {NAVY};}}
  table.sum td {{padding: 6px 4px; border-bottom: 1px solid #EDF0F6;}}
  table.sum td:first-child {{color: #6B7A99;}}
  table.sum td:last-child {{text-align: right; font-weight: 600;}}

  ol.steps {{list-style: none; counter-reset: s; padding: 0; margin: 0;}}
  ol.steps li {{counter-increment: s; position: relative; padding: 8px 0 8px 44px; font-size: .94rem; color: {NAVY};
               border-bottom: 1px solid #EDF0F6;}}
  ol.steps li::before {{content: counter(s); position: absolute; left: 4px; top: 7px; width: 28px; height: 28px;
               border-radius: 50%; background: {TEAL}; color: #fff; font-weight: 700; text-align: center; line-height: 28px;}}

  div[data-testid="stFormSubmitButton"], div:has(> div[data-testid="stFormSubmitButton"]), div:has(> div > div[data-testid="stFormSubmitButton"]) {{width: 100% !important;}}
  div[data-testid="stFormSubmitButton"] button, button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-secondaryFormSubmit"] {{width: 100% !important; font-weight: 700; padding: .6rem 0; border-radius: 10px;}}
  .stTabs [data-baseweb="tab"] {{font-weight: 600; padding: 10px 20px;}}
  .foot {{text-align: center; color: #6B7A99; font-size: .82rem; margin-top: 28px; line-height: 1.6;}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ load artifacts
def rebuild_model():
    """Retrain the chosen Random Forest exactly as train_models.py does (fast, a second or two)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    df = load_reference()
    X, y = df.drop(columns="target"), df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("model", RandomForestClassifier(n_estimators=200, random_state=42))]).fit(X_train, y_train)
    return {"pipeline": pipe, "name": "Random Forest", "X_test": X_test, "y_test": y_test}


@st.cache_resource
def load_artifacts():
    try:
        bundle = joblib.load("best_model.joblib")
    except Exception:
        # The saved model was written by another scikit-learn version (e.g. on Streamlit Cloud).
        # Rebuild it with the installed version: same data, same split, same settings.
        bundle = rebuild_model()
    with open("results.json") as f:
        results = json.load(f)
    return bundle, results


@st.cache_data
def load_reference():
    """Raw dataset, used only to compare the patient with typical healthy / diseased patients."""
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "target"]
    df = pd.read_csv("processed.cleveland.data", header=None, names=cols, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)
    return df


bundle, results = load_artifacts()
model, model_name = bundle["pipeline"], bundle["name"]
X_test, y_test = bundle["X_test"], bundle["y_test"]
y_prob = model.predict_proba(X_test)[:, 1]
ref = load_reference()

SEX = {1: "Male", 0: "Female"}
YESNO = {1: "Yes", 0: "No"}
CP = {1: "1 - Typical angina", 2: "2 - Atypical angina", 3: "3 - Non-anginal pain", 4: "4 - Asymptomatic"}
ECG = {0: "0 - Normal", 1: "1 - ST-T abnormality", 2: "2 - LV hypertrophy"}
SLOPE = {1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping"}
THAL = {3: "3 - Normal", 6: "6 - Fixed defect", 7: "7 - Reversible defect"}

# ------------------------------------------------------------------ sidebar: inputs
with st.sidebar:
    st.markdown(f"<div style='font-size:1.4rem;font-weight:800;color:{NAVY}'>❤️ CardioCheck</div>",
                unsafe_allow_html=True)
    st.caption("Enter the patient's values, then press **Predict risk**.")

    with st.form("patient_form"):
        st.markdown("**👤 Demographics**")
        age = st.slider("Age (years)", 20, 90, 54)
        sex = st.selectbox("Sex", [1, 0], format_func=SEX.get)

        st.markdown("**🩺 Symptoms and history**")
        cp = st.selectbox("Chest pain type (cp)", [1, 2, 3, 4], index=3, format_func=CP.get)
        exang = st.selectbox("Chest pain during exercise (exang)", [0, 1], format_func=YESNO.get)
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], format_func=YESNO.get)

        st.markdown("**📈 Vitals and lab values**")
        trestbps = st.slider("Resting blood pressure (mm Hg)", 80, 210, 130)
        chol = st.slider("Cholesterol (mg/dl)", 100, 600, 240)
        thalach = st.slider("Maximum heart rate achieved", 60, 210, 150)

        st.markdown("**🫀 ECG and imaging**")
        restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2], format_func=ECG.get)
        oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
        slope = st.selectbox("Slope of peak exercise ST segment", [1, 2, 3], index=1, format_func=SLOPE.get)
        ca = st.selectbox("Major vessels coloured by fluoroscopy (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia (thal)", [3, 6, 7], format_func=THAL.get)

        st.form_submit_button("🔍 Predict risk", type="primary")

    st.markdown("---")
    threshold = st.slider("Decision threshold", 0.30, 0.70, 0.50, 0.05,
                          help="Lower threshold = more patients flagged high risk "
                               "(higher recall, more false alarms).")
    st.caption("Lowering the threshold catches more sick patients but raises false alarms.")

patient = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                         exang, oldpeak, slope, ca, thal]], columns=X_test.columns)
prob = float(model.predict_proba(patient)[0, 1])
high = prob >= threshold
percentile = float((y_prob < prob).mean())

y_pred = (y_prob >= threshold).astype(int)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
base = results["test"][model_name]          # metrics at threshold 0.50 (report values)


# ------------------------------------------------------------------ helpers
def kpi(label, value):
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


def section(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def gauge(p, thr):
    """Half-circle gauge: green below the threshold, red above, needle at the predicted probability."""
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.set_aspect("equal")
    ax.add_patch(Wedge((0, 0), 1.0, 180 - 180 * thr, 180, width=0.28, color=GREEN, alpha=.9))
    ax.add_patch(Wedge((0, 0), 1.0, 0, 180 - 180 * thr, width=0.28, color=RED, alpha=.9))
    ang = np.pi * (1 - p)
    ax.plot([0, 0.78 * np.cos(ang)], [0, 0.78 * np.sin(ang)], color=NAVY, lw=3.5, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.07, color=NAVY))
    ax.text(0, -0.28, f"{p:.0%}", ha="center", fontsize=20, fontweight="bold", color=NAVY)
    ax.text(-1.0, -0.14, "0%", ha="center", fontsize=9, color="#6B7A99")
    ax.text(1.0, -0.14, "100%", ha="center", fontsize=9, color="#6B7A99")
    ax.text(0, 1.12, f"decision threshold {thr:.0%}", ha="center", fontsize=9, color="#6B7A99")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.5, 1.25)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig


def comparison_chart(p):
    """Dumbbell chart: patient value vs median of healthy and diseased patients in the dataset."""
    feats = [("Age (years)", "age", p["age"]), ("Resting BP (mm Hg)", "trestbps", p["trestbps"]),
             ("Cholesterol (mg/dl)", "chol", p["chol"]), ("Max heart rate (bpm)", "thalach", p["thalach"]),
             ("ST depression", "oldpeak", p["oldpeak"])]
    fig, axes = plt.subplots(len(feats), 1, figsize=(6.4, 4.4))
    for ax, (label, col, val) in zip(axes, feats):
        lo, hi = ref[col].min(), ref[col].max()
        h = ref.loc[ref.target == 0, col].median()
        d = ref.loc[ref.target == 1, col].median()
        ax.hlines(0, lo, hi, color="#D9DFEA", lw=6, zorder=1)
        ax.scatter([h], [0], s=90, color=GREEN, zorder=2)
        ax.scatter([d], [0], s=90, color=RED, zorder=2)
        ax.scatter([val], [0], s=150, color=NAVY, marker="D", zorder=3, edgecolor="white", linewidth=1.5)
        ax.set_xlim(lo - (hi - lo) * .04, hi + (hi - lo) * .04)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7.5, colors="#6B7A99")
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, color=NAVY, labelpad=8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#D9DFEA")
    handles = [plt.Line2D([], [], marker="o", ls="", color=GREEN, label="Healthy median"),
               plt.Line2D([], [], marker="o", ls="", color=RED, label="Disease median"),
               plt.Line2D([], [], marker="D", ls="", color=NAVY, label="This patient")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.patch.set_facecolor("white")
    return fig


def report_text():
    lines = ["CARDIOCHECK - RISK ASSESSMENT", "=" * 34,
             f"Generated: {datetime.now():%Y-%m-%d %H:%M}", f"Model: {model_name} (threshold {threshold:.2f})", "",
             "PATIENT VALUES"]
    lines += [f"  {k}: {v}" for k, v in {
        "Age": age, "Sex": SEX[sex], "Chest pain type": CP[cp], "Resting BP": trestbps, "Cholesterol": chol,
        "Fasting blood sugar > 120": YESNO[fbs], "Resting ECG": ECG[restecg], "Max heart rate": thalach,
        "Exercise-induced pain": YESNO[exang], "ST depression": oldpeak, "ST slope": SLOPE[slope],
        "Vessels coloured (ca)": ca, "Thalassemia": THAL[thal]}.items()]
    lines += ["", f"RESULT: {'HIGH RISK' if high else 'LOW RISK'}  (probability {prob:.1%})", "",
              f"Model reliability on {len(y_test)} test patients: accuracy {acc:.1%}, precision {prec:.1%}, "
              f"recall {rec:.1%}, F1 {f1:.1%}", "",
              "This tool is for education only and is not a medical diagnosis."]
    return "\n".join(lines)


# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <div class="top">
    <div>
      <h1>❤️ CardioCheck</h1>
      <p class="sub">Heart Disease Risk Screening Assistant, trained on the UCI Cleveland patient records</p>
    </div>
    <span class="badge">MODEL: {model_name.upper()}</span>
  </div>
  <div class="stats">
    <div class="stat"><div class="n">{results['n_rows']}</div><div class="t">Patients in dataset</div></div>
    <div class="stat"><div class="n">13</div><div class="t">Clinical features</div></div>
    <div class="stat"><div class="n">{base['accuracy']:.1%}</div><div class="t">Test accuracy</div></div>
    <div class="stat"><div class="n">{base['recall']:.1%}</div><div class="t">Recall (disease)</div></div>
  </div>
</div>
<div class="disclaimer">⚠️ <b>This tool is for education only and is not a medical diagnosis.</b></div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🩺 Risk assessment", "📊 Model performance",
                                  "🔍 Feature importance", "ℹ️ Method and ethics"])

# ================================================================== TAB 1
with tab1:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        cls, verdict, icon = ("high", "High risk", "🔴") if high else ("low", "Low risk", "🟢")
        st.markdown(f"""
        <div class="result {cls}">
          <div class="label">Predicted result</div>
          <div class="verdict">{icon} {verdict}</div>
          <div class="prob">Probability of heart disease: <b>{prob:.1%}</b></div>
          <div class="pct">Higher than {percentile:.0%} of the {len(y_test)} patients in the test set</div>
        </div>""", unsafe_allow_html=True)
        st.write("")
        if high:
            st.markdown("**Interpretation:** the estimated probability is **at or above** the decision threshold. "
                        "In practice, such a patient would be referred for further clinical tests.")
        else:
            st.markdown("**Interpretation:** the estimated probability is **below** the decision threshold. "
                        "This does **not** rule out heart disease; symptoms should still be taken seriously.")
        st.download_button("⬇️ Download assessment (.txt)", report_text(),
                           file_name="cardiocheck_assessment.txt", mime="text/plain")
    with right:
        with st.container(border=True):
            fig = gauge(prob, threshold)
            st.pyplot(fig)
            plt.close(fig)

    section("Model reliability (test set)")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Accuracy", f"{acc:.1%}"), unsafe_allow_html=True)
    k2.markdown(kpi("Precision", f"{prec:.1%}"), unsafe_allow_html=True)
    k3.markdown(kpi("Recall", f"{rec:.1%}"), unsafe_allow_html=True)
    k4.markdown(kpi("F1-score", f"{f1:.1%}"), unsafe_allow_html=True)
    st.caption(f"Measured on {len(y_test)} unseen test patients at threshold {threshold:.2f}.")

    section("This patient compared with the dataset")
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        with st.container(border=True):
            fig = comparison_chart(dict(age=age, trestbps=trestbps, chol=chol, thalach=thalach, oldpeak=oldpeak))
            st.pyplot(fig)
            plt.close(fig)
    with c2:
        rows = [("Age", f"{age} years"), ("Sex", SEX[sex]), ("Chest pain type", CP[cp].split(' - ')[1]),
                ("Resting blood pressure", f"{trestbps} mm Hg"), ("Cholesterol", f"{chol} mg/dl"),
                ("Fasting blood sugar > 120", YESNO[fbs]), ("Resting ECG", ECG[restecg].split(' - ')[1]),
                ("Max heart rate", f"{thalach} bpm"), ("Exercise-induced pain", YESNO[exang]),
                ("ST depression", f"{oldpeak:.1f}"), ("ST slope", SLOPE[slope].split(' - ')[1]),
                ("Vessels coloured (ca)", str(ca)), ("Thalassemia", THAL[thal].split(' - ')[1])]
        body = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
        st.markdown(f'<div class="card"><h4>📋 Patient summary</h4><table class="sum">{body}</table></div>',
                    unsafe_allow_html=True)

# ================================================================== TAB 2
with tab2:
    section(f"Test-set results: {model_name} at threshold {threshold:.2f}")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Accuracy", f"{acc:.1%}"), unsafe_allow_html=True)
    k2.markdown(kpi("Precision", f"{prec:.1%}"), unsafe_allow_html=True)
    k3.markdown(kpi("Recall", f"{rec:.1%}"), unsafe_allow_html=True)
    k4.markdown(kpi("F1-score", f"{f1:.1%}"), unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Confusion matrix**")
            fig, ax = plt.subplots(figsize=(4.4, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 16},
                        xticklabels=["No disease", "Disease"], yticklabels=["No disease", "Disease"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(f"False negatives (sick patients missed): **{cm[1, 0]}** · "
                       f"False positives (false alarms): **{cm[0, 1]}**")
    with c2:
        with st.container(border=True):
            st.markdown("**Effect of the decision threshold**")
            ths = np.arange(0.30, 0.701, 0.05)
            recs = [recall_score(y_test, (y_prob >= t).astype(int)) for t in ths]
            precs = [precision_score(y_test, (y_prob >= t).astype(int), zero_division=0) for t in ths]
            fig, ax = plt.subplots(figsize=(4.8, 3.5))
            ax.plot(ths, recs, marker="o", color=RED, label="Recall")
            ax.plot(ths, precs, marker="s", color=NAVY, label="Precision")
            ax.axvline(threshold, color=GREY, ls="--", lw=1)
            ax.set_xlabel("Decision threshold")
            ax.set_ylabel("Score")
            ax.set_ylim(0.5, 1.02)
            ax.grid(alpha=.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Lower threshold: higher recall, lower precision.")

    section("Model comparison (threshold 0.50)")
    names = list(results["test"].keys())
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(9, 3.2))
        xs = np.arange(len(names))
        w = 0.26
        for i, (metric, color) in enumerate([("accuracy", NAVY), ("recall", RED), ("f1", TEAL)]):
            vals = [results["test"][n][metric] for n in names]
            bars = ax.bar(xs + (i - 1) * w, vals, w, label={"f1": "F1-score"}.get(metric, metric.title()), color=color)
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=7.5, padding=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([("★ " if n == model_name else "") + n for n in names], fontsize=9)
        ax.set_ylim(0.6, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    rows = []
    for name, r in results["test"].items():
        rows.append({"Model": ("★ " if name == model_name else "") + name,
                     "5-fold CV accuracy": f"{results['cv'][name]['cv_mean']:.3f} ± {results['cv'][name]['cv_std']:.3f}",
                     "Test accuracy": round(r["accuracy"], 3), "Precision": round(r["precision"], 3),
                     "Recall": round(r["recall"], 3), "F1-score": round(r["f1"], 3)})
    st.dataframe(pd.DataFrame(rows).set_index("Model"))
    st.caption(f"★ Chosen model: **{model_name}** (highest recall on the disease class, then F1). "
               "In a screening tool, recall matters most because a false negative tells a sick patient they are healthy.")

# ================================================================== TAB 3
with tab3:
    section("Which inputs matter most to the Random Forest?")
    rf = model.named_steps.get("model")
    if hasattr(rf, "feature_importances_"):
        pretty = {"age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting BP",
                  "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
                  "thalach": "Max heart rate", "exang": "Exercise-induced pain", "oldpeak": "ST depression",
                  "slope": "ST slope", "ca": "Vessels coloured", "thal": "Thalassemia"}
        imp = pd.Series(rf.feature_importances_, index=[pretty[c] for c in X_test.columns]).sort_values()
        colors = [RED if i >= len(imp) - 3 else GREY for i in range(len(imp))]
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            bars = ax.barh(imp.index, imp.values, color=colors)
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in imp.values], fontsize=8, padding=3)
            ax.set_xlabel("Importance (mean decrease in Gini impurity)")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        top = list(imp.index[::-1][:3])
        st.markdown(f"The three most influential features are **{top[0]}**, **{top[1]}** and **{top[2]}** "
                    "(red bars). Thalassemia (thallium scan) result, maximum exercise heart rate, chest-pain type "
                    "and the number of blocked vessels are well-known clinical indicators, so the ranking is "
                    "medically plausible. Importances show what the model uses, not what causes disease.")
    else:
        st.info("Feature importances are available only for tree-based models.")

# ================================================================== TAB 4
with tab4:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""
        <div class="card"><h4>🧪 Method</h4>
        <ol class="steps">
          <li>Load the UCI Cleveland file and replace "?" with missing values</li>
          <li>Fill missing values with the median (SimpleImputer)</li>
          <li>Scale the features (StandardScaler)</li>
          <li>Stratified 80/20 train and test split</li>
          <li>Train four models, compare them with 5-fold cross-validation and tune the Random Forest (GridSearchCV)</li>
          <li>Evaluate with a confusion matrix, accuracy, precision, recall and F1</li>
          <li>Serve the chosen model in this Streamlit app</li>
        </ol></div>""", unsafe_allow_html=True)
    with b:
        sc, cc = results["sex_counts"], results["class_counts"]
        st.markdown(f"""
        <div class="card"><h4>📚 About the data</h4>
        <ul>
          <li><b>Source:</b> UCI Heart Disease, Cleveland subset</li>
          <li><b>Patients:</b> {results['n_rows']} ({cc['0']} without disease, {cc['1']} with disease)</li>
          <li><b>Sex:</b> {sc['1']} male, {sc['0']} female (a clear imbalance)</li>
          <li><b>Missing values:</b> {results['missing'].get('ca', 0)} in <i>ca</i>, {results['missing'].get('thal', 0)} in <i>thal</i></li>
        </ul></div>
        <div style="height:14px"></div>
        <div class="card"><h4>⚖️ Limits and ethics</h4>
        <ul>
          <li><b>Small dataset:</b> only {len(y_test)} test patients, so results can change with another split</li>
          <li><b>Bias:</b> far more men than women, so it may be less reliable for women</li>
          <li><b>False negatives:</b> telling a sick patient they are healthy is the most dangerous error</li>
          <li><b>Use with a doctor:</b> it can support, but never replace, clinical judgement</li>
        </ul></div>""", unsafe_allow_html=True)

st.markdown(f'<div class="foot">CardioCheck · Machine Learning, Assignment 3 / CCP Project · {CLASS_NAME}<br>'
            f'{AUTHOR} ({REG_NO}) · Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology</div>',
            unsafe_allow_html=True)
