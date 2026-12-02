# Parkinson's Medication ON/OFF Classifier - Classroom Demo

Wearable accelerometer -> features -> Random Forest -> predicted medication state (ON / OFF), with a Streamlit web interface.

**Important:** trained on SIMULATED data only (no real patient data). Results show the pipeline works, not clinical accuracy. Not a medical device; no medical or exercise advice.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Open the link it prints (http://localhost:8501). Pick `SIMULATED_ON_example.csv` or `SIMULATED_OFF_example.csv`, or upload your own CSV (3 columns x,y,z in g, 50 Hz, no header, >= 10 s).
The first run trains the model automatically if `models/` is missing. To retrain manually: `python train.py` (takes ~10 s).

## Files
- `common.py` simulator, feature extraction (tremor 3.5-7 Hz power, slow-movement power, entropy, peak frequency)
- `train.py` simulates 30 patients, trains Random Forest, patient-held-out 5-fold CV (AUC ~0.99, accuracy ~0.94 on simulated data)
- `app.py` Streamlit interface
- `models/`, `samples/`

## Clinical meaning and limits
OFF = medication wearing off (more rest tremor, slower smaller movement). ON = medication effective. These rules are written into the simulator, so the model just learns them back.

## Future work (real data)
Retrain on PD-BioStampRC21 (ON/OFF-annotated wearable data for a PD subset) or the Levodopa Response Study (Synapse); both require registration/agreement. Evaluate on held-out patients, then clinical validation. Exercise-timing advice would need clinician input.
