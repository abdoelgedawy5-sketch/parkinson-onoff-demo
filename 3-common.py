import numpy as np, pandas as pd
FS = 50          # Hz
WIN = 500        # 10 s windows
STEP = 250
CH = ["x", "y", "z"]

def simulate_recording(state, subject_seed, seconds=60, seed=None):
    """SIMULATED wrist-accelerometer signal (g units). state: 'ON' or 'OFF'.
    Idea: OFF = stronger 4-6 Hz rest tremor, slower/smaller voluntary movement (bradykinesia).
          ON  = weaker tremor, larger/faster voluntary movement. Each simulated patient has own baseline,
          and noise is large so the two states overlap."""
    sr = np.random.default_rng(subject_seed)
    base_tremor = sr.uniform(0.02, 0.10); base_move = sr.uniform(0.10, 0.25)
    tremor_f = sr.uniform(4.2, 5.8); noise = sr.uniform(0.02, 0.05)
    rng = np.random.default_rng(seed)
    n = seconds * FS; t = np.arange(n) / FS
    off = state == "OFF"
    tremor_amp = base_tremor * (rng.uniform(1.2, 2.6) if off else rng.uniform(0.4, 1.3))
    move_amp = base_move * (rng.uniform(0.35, 0.85) if off else rng.uniform(0.8, 1.5))
    move_f = rng.uniform(0.6, 1.2) * (0.8 if off else 1.2)
    out = []
    for c in range(3):
        env = 0.5 + 0.5 * np.sin(2*np.pi*rng.uniform(0.02, 0.08)*t + rng.uniform(0, 6.28))
        tr = tremor_amp * env * np.sin(2*np.pi*tremor_f*t + rng.uniform(0, 6.28))
        mv = move_amp * np.sin(2*np.pi*move_f*t + rng.uniform(0, 6.28)) * (0.6 + 0.4*np.sin(2*np.pi*0.1*t))
        out.append(tr + mv + rng.normal(0, noise, n) + (1.0 if c == 2 else 0.0))
    return pd.DataFrame(np.array(out).T, columns=CH)

def window_features(w):
    f = np.fft.rfftfreq(w.shape[0], 1/FS)
    mag = np.linalg.norm(w, axis=1); mag = mag - mag.mean()
    feats = []
    for x in [w[:, 0], w[:, 1], w[:, 2], mag]:
        x = x - x.mean()
        psd = np.abs(np.fft.rfft(x))**2 / len(x)
        tot = psd[1:].sum() + 1e-12
        tre = psd[(f >= 3.5) & (f < 7.0)].sum()
        mov = psd[(f >= 0.3) & (f < 3.5)].sum()
        p = psd[1:] / tot
        feats += [np.log(x.std() + 1e-9), np.log(tre + 1e-12), np.log(mov + 1e-12),
                  tre / (tre + mov + 1e-12), f[1:][np.argmax(psd[1:])], -(p*np.log(p+1e-12)).sum()]
    return np.array(feats)

FEAT_NAMES = [f"{s}_{n}" for s in ["x","y","z","mag"] for n in
              ["log_std","log_tremor_power","log_movement_power","tremor_ratio","peak_freq","spectral_entropy"]]

def load_raw(src):
    df = pd.read_csv(src, sep=None, engine="python", header=None)
    df = df.iloc[:, :3]; df.columns = CH
    return df.apply(pd.to_numeric, errors="coerce").dropna()

def windows_from_df(df):
    X = df[CH].values.astype(float)
    F, idx = [], []
    for s in range(0, len(X)-WIN+1, STEP):
        F.append(window_features(X[s:s+WIN])); idx.append(s)
    return np.array(F), np.array(idx)
