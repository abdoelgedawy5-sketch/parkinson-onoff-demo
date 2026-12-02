import json, glob, os, numpy as np, joblib, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

st.set_page_config(page_title="Parkinson ON/OFF Demo", layout="wide")
if not os.path.exists("models/onoff_rf.joblib"):
    import subprocess, sys
    with st.spinner("First run: training the model on simulated data (about 10 s)..."):
        subprocess.run([sys.executable, "train.py"], check=True)
model = joblib.load("models/onoff_rf.joblib")
M = json.load(open("models/metrics.json"))

st.title("Parkinson's Medication ON/OFF State Classifier (Classroom Demo)")
st.error("SIMULATED DATA ONLY. The model is trained on synthetic accelerometer signals, so its accuracy says nothing about real patients. "
         "Not a medical device. No medical or exercise advice is given.")
tab1, tab2 = st.tabs(["Classify a recording", "About / limits"])

with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        samples = sorted(glob.glob("samples/*.csv"))
        ch = st.selectbox("Sample recording", ["(none)"] + [os.path.basename(s) for s in samples])
        up = st.file_uploader("...or upload a CSV: 3 columns (x, y, z wrist acceleration in g), 50 Hz, no header", type=["csv", "txt"])
        st.caption("Meaning of the output: OFF = predicted medication wearing-off period (more tremor, slower movement). "
                   "ON = predicted medication effective period.")
    src = up if up is not None else (f"samples/{ch}" if ch != "(none)" else None)
    if src is None:
        c2.info("Pick a sample or upload a file.")
    else:
        df = load_raw(src)
        F, idx = windows_from_df(df)
        if len(F) == 0:
            c2.error("Recording too short: need at least 10 seconds (500 samples).")
        else:
            p = model.predict_proba(F)[:, 1]; t = (idx + WIN/2) / FS
            pm = float(p.mean())
            with c1:
                st.metric("Predicted state", "OFF" if pm >= .5 else "ON")
                st.metric("P(OFF), average", f"{pm*100:.0f}%")
                st.metric("Windows analysed", len(F))
            with c2:
                fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
                ax[0].plot(np.arange(len(df))/FS, df["x"].values, lw=.5); ax[0].set_ylabel("Acc x (g)")
                ax[1].plot(t, p, color="crimson", marker="o"); ax[1].axhline(.5, ls="--", color="gray")
                ax[1].set_ylim(0, 1); ax[1].set_ylabel("P(OFF)"); ax[1].set_xlabel("Time (s)")
                st.pyplot(fig)
            st.write("Each point is a 10-second window. Above 0.5 the model says OFF.")

with tab2:
    st.subheader("What this is")
    st.write("A pipeline demo: wearable accelerometer -> 24 signal features per 10 s window (tremor-band 3.5-7 Hz power, slow-movement power, spectral entropy, peak frequency) -> Random Forest -> ON/OFF.")
    st.write("Training data: 30 simulated patients x 2 states x 4 recordings. OFF is simulated as stronger 4-6 Hz tremor and smaller, slower movement; ON as weaker tremor and larger, faster movement. Each patient has own baseline and noise.")
    st.write("Evaluation: 5-fold CV with whole simulated patients held out.")
    st.table({"Metric": ["AUC", "Accuracy", "Sensitivity (OFF)", "Specificity (ON)", "Windows"],
              "Value": [f"{M['auc']:.2f}", f"{M['accuracy']:.2f}", f"{M['sensitivity_off']:.2f}", f"{M['specificity_on']:.2f}", M["n_windows"]]})
    st.warning("These numbers measure how well the model recovers the rules we put into the simulator. They are NOT evidence of real-world performance.")
    st.subheader("Future work with real data")
    st.write("Retrain on a real labelled dataset such as PD-BioStampRC21 (PhysioNet/IEEE DataPort, wearable sensors with medication ON/OFF annotations in a PD subset) "
             "or the Levodopa Response Study (Synapse). Both need registration/data-use agreement. Use patient-level held-out evaluation, "
             "and clinical validation, before any claim. Exercise-timing suggestions would need clinician input and are not included.")
