import numpy as np, json, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, confusion_matrix
from common import *
import os
os.makedirs('models',exist_ok=True); os.makedirs('samples',exist_ok=True)
X, y, g = [], [], []
for subj in range(30):                        # 30 simulated patients
    for state in ["ON", "OFF"]:
        for r in range(4):                    # 4 simulated recordings each
            df = simulate_recording(state, subject_seed=subj, seconds=60, seed=subj*1000 + r*10 + (state=="OFF"))
            F, _ = windows_from_df(df)
            X += list(F); y += [int(state == "OFF")]*len(F); g += [subj]*len(F)
X, y, g = np.array(X), np.array(y), np.array(g)
mk = lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0)
oof = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, y, g):   # whole simulated patients held out
    oof[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
pred = (oof >= .5).astype(int)
M = dict(n_windows=int(len(y)), n_patients=30, auc=float(roc_auc_score(y, oof)), accuracy=float(accuracy_score(y, pred)),
         sensitivity_off=float(recall_score(y, pred)), specificity_on=float(recall_score(y, pred, pos_label=0)),
         confusion=confusion_matrix(y, pred).tolist())
print(json.dumps(M, indent=1))
json.dump(M, open("models/metrics.json", "w"), indent=1)
joblib.dump(mk().fit(X, y), "models/onoff_rf.joblib")
for state in ["ON", "OFF"]:
    simulate_recording(state, subject_seed=9001, seconds=60, seed=77).to_csv(f"samples/SIMULATED_{state}_example.csv", header=False, index=False)
