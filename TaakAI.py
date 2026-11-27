"""HMS EEG classification: simple scikit-learn teaching baseline.

Run in a Kaggle notebook with the HMS competition dataset attached, or locally:
    python hms_sklearn_starter.py --data-dir /path/to/hms-harmful-brain-activity-classification

Requires: numpy, pandas, scipy, scikit-learn, pyarrow.
This is a teaching baseline, not a competitive Kaggle solution.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold #Juist zoals de baseline K-fold gaan gebruiken
from joblib import Parallel, delayed    # parallell reading zodat alle eeg's tesamen sneller gelezen kunnen worden

TARGETS = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
FS = 200
# A small, interpretable subset of EEG electrodes (not the EKG channel).
CHANNELS = ["Fp1", "F7", "T3", "T5", "O1", "Fp2", "F8", "T4", "T6", "O2",
            "F3", "C3", "P3", "F4", "C4", "P4"]  # andere elektroden toevoegen, deze gebruiken in de bipolaire analyse
BANDS = [(0.5, 1), (1, 2), (2, 3), (3, 4),  # delta band opsplitsen
         (4, 8), (8, 13), (13, 30)]
BIPOLAR = [("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),   # left lateral (LL)
           ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),   # right lateral (RL)
           ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),   # left parasagittal (LP)
           ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")]   # right parasagittal (RP)
REGIONS = ["LL", "RL", "LP", "RP"]      #De 4 regios van de spectogrammen
SPEC_BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 20)}
N_FOLDS = 5



def extract_features(eeg_path, offset_seconds=0.0):
    """Extract features from the central 10 s of a 50 s annotated segment.

    train.csv offsets refer to the START of each 50 s segment; the labels
    concern its central 10 s. Test EEG files are exactly 50 s long.
    """
    frame = pd.read_parquet(eeg_path)
    channels = CHANNELS             # 10 kanalen gebruiken om de bipolaire paren op te stellen
    for c in channels:
            if c not in frame.columns:
                frame[c] = np.nan

    start = int(round((float(offset_seconds) + 20.0) * FS))
    end = start + 10 * FS

    start_50, end_50 = start - 20 * FS, end + 20 * FS       #Ook de gehele 50 seconden toevoegen
    if start_50 < 0 or end_50 > len(frame):
        raise ValueError(f"EEG window outside file: {eeg_path}, offset={offset_seconds}")

    segment = frame.iloc[start:end][channels].to_numpy(dtype=np.float64, copy=True)
    context = frame.iloc[start_50:end_50][channels].to_numpy(dtype=np.float64, copy=True)
    
    # Zelfde opkuis van de elektrodes al sin de originele template
    # Nu ook per 10 seconden en per 50 seconden windows, zo blijven de centrale features identiek
    for window in (segment, context):
        for j in range(len(channels)):
            x = window[:, j]
            if not np.isfinite(x).any():
                x = np.zeros_like(x)
            else:
                fill = np.nanmedian(x[np.isfinite(x)])
                x = np.where(np.isfinite(x), x, fill)
            window[:, j] = x

    # Zelfde 7 features als eerder berekenen, nu per bipolair signaal ipv per elektrode
    # Op deze manier invloed van de "montage" aanpassen, niet naar hoeveel we van de hersenen kijken
    col = {c: j for j, c in enumerate(channels)}
    features = []
    context_features = []

    for a, b in BIPOLAR:
        x = segment[:, col[a]] - segment[:, col[b]]
        features.extend([np.mean(x), np.std(x), np.ptp(x)])
        frequencies, psd = welch(x, fs=FS, nperseg=min(800, len(x)))    #800 samples = 4 s segmenten -> 0.25 Hz Tussen frequency bins, want anders zou er maar 1 zitten in de eerste subband van delta
        for low, high in BANDS:
            mask = (frequencies >= low) & (frequencies < high)
            features.append(np.log1p(np.sum(psd[mask])))

        #Hetzelfde doen als bij de 10 seconden windows maar dan voor de 50 seconden windows 
        x50 = context[:, col[a]] - context[:, col[b]]
        frequencies, psd = welch(x50, fs=FS, nperseg=800)
        for low, high in BANDS:
            mask = (frequencies >= low) & (frequencies < high)
            context_features.append(np.log1p(np.sum(psd[mask])))

    return np.asarray(features + context_features, dtype=np.float32) 



# 88 features van de 10 min spectogrammen nemen, exact hetzelfde zoals in de baseline
# Per regio (4 zones) en per band mean, std, min en max over de tijd
# Log band power (64 features), relatieve band power (16 features) en assymetrie van de gemiddelde log power (8 features)
def spectrogram_features(spec_path, offset_seconds=0.0, is_test=False):
    # Sommige spectogram rijen zijn leeg (gebleken uit data anlyse)     
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    spec = pd.read_parquet(spec_path)
    if is_test:
        start = max(0, (len(spec) - 300) // 2)
        spec = spec.iloc[start:start + 300]
    else:
        t = spec["time"].to_numpy()
        spec = spec[(t >= offset_seconds) & (t < offset_seconds + 600)]
    columns = [c for c in spec.columns if c != "time"]
    values = spec[columns].to_numpy(dtype=np.float64)
    freq = np.array([float(c.split("_")[1]) for c in columns])
    region = np.array([c.split("_")[0] for c in columns])

    feats = {}
    total = {r: 0.0 for r in REGIONS}
    band_power = {}
    for r in REGIONS:
        for b, (lo, hi) in SPEC_BANDS.items():
            idx = (region == r) & (freq >= lo) & (freq < hi)
            p = np.nanmean(values[:, idx], axis=1) if len(values) else np.zeros(1)  
            lp = np.log1p(np.nan_to_num(p, nan=0.0).clip(min=0))
            feats[f"{r}_{b}_mean"], feats[f"{r}_{b}_std"] = lp.mean(), lp.std()
            feats[f"{r}_{b}_min"], feats[f"{r}_{b}_max"] = lp.min(), lp.max()
            band_power[(r, b)] = np.nanmean(p) if np.isfinite(p).any() else 0.0
            total[r] += band_power[(r, b)]
    for (r, b), v in band_power.items():
        feats[f"{r}_{b}_rel"] = v / (total[r] + 1e-6)
    for b in SPEC_BANDS:
        feats[f"asym_lat_{b}"] = feats[f"LL_{b}_mean"] - feats[f"RL_{b}_mean"]
        feats[f"asym_par_{b}"] = feats[f"LP_{b}_mean"] - feats[f"RP_{b}_mean"]
    return np.nan_to_num(np.asarray(list(feats.values()), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def build_spectrogram_features(metadata, spec_folder, is_train=True):
    # Spectogram features van elke rij, parallell lezen zoals andere functie van de features
    jobs = (delayed(spectrogram_features)(spec_folder / f"{row.spectrogram_id}.parquet",
                                          row.spectrogram_label_offset_seconds if is_train else 0.0, not is_train)
            for row in metadata.itertuples(index=False))
    S = Parallel(n_jobs=-1, batch_size=64, verbose=5)(jobs)
    print(f"  Extracted {len(S)} spectrograms")
    return np.vstack(S)

def build_features(metadata, eeg_folder, is_train=True):
    jobs = (delayed(extract_features)(eeg_folder / f"{row.eeg_id}.parquet",
                                      row.eeg_label_offset_seconds if is_train else 0.0)
            for row in metadata.itertuples(index=False))
    X = Parallel(n_jobs=-1, batch_size=64, verbose=5)(jobs)
    print(f"  Extracted {len(X)} recordings")
    return np.vstack(X)

#Zelfde build_features, maar alle CPU cores gebruiken, verder 

def to_probabilities(p):        #Vervangt align_proba, want regressor gebruikt 6 klassen, enkel ervoor zorgen dat een kans van 0 niet 0 is, maar heel klein
    return np.clip(p, 1e-8, None) / np.clip(p, 1e-8, None).sum(axis=1, keepdims=True)


#KL divergentie functie toevoegen zoals in baseline, zo kan deze meerdere keren gebruikt worden voor de folds
def kl_div(y_true, y_pred):
    y_true = np.clip(y_true, 1e-12, 1.0)
    return np.mean(np.sum(y_true * (np.log(y_true) - np.log(y_pred)), axis=1))


#Cross-validation functie toevoegen, zie verslag voor uitleg, kan hergebruikt worden in main
def patient_folds(full_train, n_folds=N_FOLDS):
    eegs = full_train.drop_duplicates(subset="eeg_id").reset_index(drop=True)
    fold = np.full(len(eegs), -1)
    for k, (_, val) in enumerate(GroupKFold(n_splits=n_folds).split(eegs, groups=eegs["patient_id"])):
        fold[val] = k
    return pd.Series(fold, index=eegs["patient_id"]).groupby(level=0).first()

    #Patient land altijd in dezeflde fold, ook elke run geeft dezelfde folds wegens de bouw van de GroupKFold funcit

def main():
    parser = argparse.ArgumentParser()
    kaggle_paths = [Path("/kaggle/input/competitions/hms-harmful-brain-activity-classification"),   
                    Path("/kaggle/input/hms-harmful-brain-activity-classification")]
    parser.add_argument("--data-dir", type=Path,
                        default=next((p for p in kaggle_paths if (p / "train.csv").exists()), kaggle_paths[0]))     #Aangezien soms de paden niet werken
    parser.add_argument("--max-train", type=int, default= 0, help="Limit examples for a quick classroom run; 0 uses all rows")  #Default = 0 zorgt voor alle data
    parser.add_argument("--submission", action="store_true", default=True, help="Also predict the provided test EEGs")
    args, _ = parser.parse_known_args()

    full_train = pd.read_csv(args.data_dir / "train.csv")
    folds = patient_folds(full_train)  #Folds functie oproepen in main


    # Keep one annotated window per EEG for a fast, simple starting point.
    train = full_train.drop_duplicates(subset="eeg_id").reset_index(drop=True)
    if args.max_train > 0 and len(train) > args.max_train:
        train = train.sample(n=args.max_train, random_state=42).reset_index(drop=True)

    # Soft targets are the normalized expert votes; RF gaat nu werken op de soft labels
    # Harde labels enkel voor accuracy en log loss
    votes = train[TARGETS].to_numpy(dtype=float)
    soft_targets = votes / votes.sum(axis=1, keepdims=True)
    hard_targets = np.argmax(soft_targets, axis=1)

    print("Extracting training EEG features...")
    X = build_features(train, args.data_dir / "train_eegs", is_train=True)
    print("Extracting training spectrogram features...") 
    X = np.hstack([X, build_spectrogram_features(train, args.data_dir / "train_spectrograms", is_train=True)])
    print(f"Feature matrix: {X.shape}")

    # 5-fold cross-validation gegroepeerd per patient. Elke EEG exact 1x voorspeld door model dat patient nog niet heeft gezien
    fold = train["patient_id"].map(folds).to_numpy()
    oof = np.zeros_like(soft_targets)        # model predicties
    oof_prior = np.zeros_like(soft_targets)  # referentie: gemiddelde verdeling van de stemmen van de train folds
    rows = []
    for k in range(N_FOLDS):
        tr, va = fold != k, fold == k
        # RF regressor op de verdeling van de stemmen, "sqrt" is default van de classifier, al de rest ook default features ==> gaat enkel labels aanpassen
        model = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1
        )
        model.fit(X[tr], soft_targets[tr])  
        oof[va] = to_probabilities(model.predict(X[va])) 
        oof_prior[va] = soft_targets[tr].mean(axis=0)
        rows.append({"fold": k, "n_val": int(va.sum()),
                     "kl_prior": kl_div(soft_targets[va], oof_prior[va]),
                     "kl_model": kl_div(soft_targets[va], oof[va]),
                     "accuracy": accuracy_score(hard_targets[va], oof[va].argmax(axis=1))})
        print(f"  fold {k}: n={rows[-1]['n_val']}, prior KL={rows[-1]['kl_prior']:.4f}, "
              f"model KL={rows[-1]['kl_model']:.4f}")
    per_fold = pd.DataFrame(rows)
    
    # van alles printen van alle folds
    hi = votes.sum(axis=1) >= 10  # Net zoals template ook enkel rijen selecteren met meer dan 10 votes, aangezien er veel zijn met extreem weinig votes
    kl_model, kl_prior = kl_div(soft_targets, oof), kl_div(soft_targets, oof_prior)
    print(f"\nRows: {len(train)} from {train['patient_id'].nunique()} patients; "
          f"{hi.sum()} rows with >= 10 votes")
    print(f"Validation accuracy (consensus/majority class): {accuracy_score(hard_targets, oof.argmax(axis=1)):.4f}")
    print(f"Validation log loss (hard labels): {log_loss(hard_targets, oof, labels=np.arange(6)):.4f}")
    print(f"CV KL prior:  {kl_prior:.4f}")
    print(f"CV KL model:  {kl_model:.4f}  (fold mean {per_fold.kl_model.mean():.4f} "
          f"+- {per_fold.kl_model.std():.4f} sd)")
    print(f"Gain vs prior: {1 - kl_model / kl_prior:.1%}")
    print(f"CV KL on rows with >= 10 votes: prior {kl_div(soft_targets[hi], oof_prior[hi]):.4f}, "
          f"model {kl_div(soft_targets[hi], oof[hi]):.4f}")

    #Sectie toevoegen om niet manueel elke keer 2000 of 5000 in te voeren, deze waarden komen overeen met eerdere tests
    all_eegs = full_train.drop_duplicates(subset="eeg_id").reset_index(drop=True)
    for n_ref in (2000, 5000):
        if len(train) <= n_ref:
            continue
        ref = train["eeg_id"].isin(all_eegs.sample(n=n_ref, random_state=42)["eeg_id"]).to_numpy()
        print(f"\nOn the {n_ref} EEGs of the --max-train {n_ref} run: prior {kl_div(soft_targets[ref], oof_prior[ref]):.4f}, "
              f"model {kl_div(soft_targets[ref], oof[ref]):.4f}, "
              f">= 10 votes model {kl_div(soft_targets[ref & hi], oof[ref & hi]):.4f}")
        print("  model KL per fold: " + ", ".join(
            f"{kl_div(soft_targets[ref & (fold == k)], oof[ref & (fold == k)]):.4f}" for k in range(N_FOLDS)))

    if args.submission:
        print("Refitting on all selected training recordings...")
        model.fit(X, soft_targets)
        test = pd.read_csv(args.data_dir / "test.csv")
        print("Extracting test EEG features...")
        X_test = build_features(test, args.data_dir / "test_eegs", is_train=False)
        X_test = np.hstack([X_test, build_spectrogram_features(
            test, args.data_dir / "test_spectrograms", is_train=False)])
        pred = to_probabilities(model.predict(X_test))
        submission = pd.DataFrame(pred, columns=TARGETS)
        submission.insert(0, "eeg_id", test["eeg_id"].to_numpy())
        submission.to_csv("submission.csv", index=False)
        print("Saved submission.csv")


if __name__ == "__main__":
    main()


"""
====================== BASIS TEMPLATE ===========================
2000 recordings
Validation accuracy (consensus/majority class): 0.4895
Validation log loss (hard labels): 1.4694
Validation KL divergence (soft expert votes): 1.1854


5000 recordings
Validation accuracy (consensus/majority class): 0.4607
Validation log loss (hard labels): 1.4537
Validation KL divergence (soft expert votes): 1.2031

====================== RUN 1 MET CROSS VALIDATION ====================
fold 0: n=384, prior KL=1.2726, model KL=1.1608
  fold 1: n=407, prior KL=1.2491, model KL=1.1012
  fold 2: n=389, prior KL=1.3396, model KL=1.2482
  fold 3: n=411, prior KL=1.2982, model KL=1.1696
  fold 4: n=409, prior KL=1.2566, model KL=1.0908

Rows: 2000 from 761 patients; 621 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.4920
Validation log loss (hard labels): 1.4159
CV KL prior:  1.2828
CV KL model:  1.1532  (fold mean 1.1541 +- 0.0631 sd)
Gain vs prior: 10.1%
CV KL on rows with >= 10 votes: prior 0.9149, model 0.8546

====================== RUN 2 MET CROSS VALIDATION ====================
fold 0: n=1019, prior KL=1.2839, model KL=1.1950
  fold 1: n=1012, prior KL=1.2490, model KL=1.1232
  fold 2: n=976, prior KL=1.2781, model KL=1.1837
  fold 3: n=994, prior KL=1.2923, model KL=1.1581
  fold 4: n=999, prior KL=1.2651, model KL=1.0637

Rows: 5000 from 1276 patients; 1617 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.4866
Validation log loss (hard labels): 1.4183
CV KL prior:  1.2736
CV KL model:  1.1447  (fold mean 1.1447 +- 0.0531 sd)
Gain vs prior: 10.1%
CV KL on rows with >= 10 votes: prior 0.9099, model 0.8737

! ! ! ! ! ! ! ! ! ! ! Volgende runs zullen ook cross validatie hebben ! ! ! ! ! ! ! ! ! ! 

====================== RUN 1 MET RF REGRESSOR ======================
fold 0: n=384, prior KL=1.2726, model KL=1.1573
  fold 1: n=407, prior KL=1.2491, model KL=1.1053
  fold 2: n=389, prior KL=1.3396, model KL=1.2267
  fold 3: n=411, prior KL=1.2982, model KL=1.1434
  fold 4: n=409, prior KL=1.2566, model KL=1.0713

Rows: 2000 from 761 patients; 621 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.4900
Validation log loss (hard labels): 1.4117
CV KL prior:  1.2828
CV KL model:  1.1398  (fold mean 1.1408 +- 0.0586 sd)
Gain vs prior: 11.2%
CV KL on rows with >= 10 votes: prior 0.9149, model 0.8315

====================== RUN 2 MET RF REGRESSOR ======================
 fold 0: n=1019, prior KL=1.2839, model KL=1.1604
  fold 1: n=1012, prior KL=1.2490, model KL=1.0990
  fold 2: n=976, prior KL=1.2781, model KL=1.1450
  fold 3: n=994, prior KL=1.2923, model KL=1.1359
  fold 4: n=999, prior KL=1.2651, model KL=1.0693

Rows: 5000 from 1276 patients; 1617 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.4826
Validation log loss (hard labels): 1.4007
CV KL prior:  1.2736
CV KL model:  1.1219  (fold mean 1.1219 +- 0.0371 sd)
Gain vs prior: 11.9%
CV KL on rows with >= 10 votes: prior 0.9099, model 0.8299


###################### MEER DATA BEKIJKEN ########################
Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=1.1492
  fold 1: n=3418, prior KL=1.2853, model KL=1.0837
  fold 2: n=3418, prior KL=1.2746, model KL=1.1074
  fold 3: n=3418, prior KL=1.3090, model KL=1.1328
  fold 4: n=3417, prior KL=1.2951, model KL=1.0588

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.4919
Validation log loss (hard labels): 1.3779
CV KL prior:  1.2947
CV KL model:  1.1064  (fold mean 1.1064 +- 0.0364 sd)
Gain vs prior: 14.5%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.8252

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 1.1061, >= 10 votes model 0.8360
  model KL per fold: 1.1371, 1.0525, 1.1913, 1.1182, 1.0371

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 1.1036, >= 10 votes model 0.8370
  model KL per fold: 1.1353, 1.0718, 1.1348, 1.1252, 1.0516



################# Bipolaire kanalen gebruiken ###################
Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=1.0425
  fold 1: n=3418, prior KL=1.2853, model KL=1.0101
  fold 2: n=3418, prior KL=1.2746, model KL=1.0178
  fold 3: n=3418, prior KL=1.3090, model KL=1.0162
  fold 4: n=3417, prior KL=1.2951, model KL=0.9972

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5296
Validation log loss (hard labels): 1.2816
CV KL prior:  1.2947
CV KL model:  1.0167  (fold mean 1.0167 +- 0.0165 sd)
Gain vs prior: 21.5%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.7547

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 1.0178, >= 10 votes model 0.7530
  model KL per fold: 1.0198, 0.9795, 1.0983, 1.0137, 0.9817

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 1.0120, >= 10 votes model 0.7609
  model KL per fold: 1.0217, 0.9881, 1.0451, 1.0089, 0.9969



################### MEER BIPOLAIRE PAREN #####################"
Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=1.0471
  fold 1: n=3418, prior KL=1.2853, model KL=0.9955
  fold 2: n=3418, prior KL=1.2746, model KL=1.0037
  fold 3: n=3418, prior KL=1.3090, model KL=1.0208
  fold 4: n=3417, prior KL=1.2951, model KL=0.9894

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5289
Validation log loss (hard labels): 1.2765
CV KL prior:  1.2947
CV KL model:  1.0113  (fold mean 1.0113 +- 0.0232 sd)
Gain vs prior: 21.9%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.7514

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 1.0114, >= 10 votes model 0.7522
  model KL per fold: 1.0101, 0.9592, 1.0827, 1.0157, 0.9921

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 1.0064, >= 10 votes model 0.7600
  model KL per fold: 1.0280, 0.9754, 1.0257, 1.0162, 0.9874  

################### Fijnere delta banden ######################
Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=1.0015
  fold 1: n=3418, prior KL=1.2853, model KL=0.9558
  fold 2: n=3418, prior KL=1.2746, model KL=0.9547
  fold 3: n=3418, prior KL=1.3090, model KL=0.9711
  fold 4: n=3417, prior KL=1.2951, model KL=0.9597

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5494
Validation log loss (hard labels): 1.2291
CV KL prior:  1.2947
CV KL model:  0.9686  (fold mean 0.9686 +- 0.0195 sd)
Gain vs prior: 25.2%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.7105

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9711, >= 10 votes model 0.7144
  model KL per fold: 0.9748, 0.9174, 1.0369, 0.9722, 0.9572

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.9630, >= 10 votes model 0.7155
  model KL per fold: 0.9772, 0.9293, 0.9816, 0.9707, 0.9569

################### 50 seconden windows mee in rekening brengen #######################
Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=0.9911
  fold 1: n=3418, prior KL=1.2853, model KL=0.9406
  fold 2: n=3418, prior KL=1.2746, model KL=0.9349
  fold 3: n=3418, prior KL=1.3090, model KL=0.9642
  fold 4: n=3417, prior KL=1.2951, model KL=0.9460

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5543
Validation log loss (hard labels): 1.2156
CV KL prior:  1.2947
CV KL model:  0.9554  (fold mean 0.9554 +- 0.0228 sd)
Gain vs prior: 26.2%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.7002

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9598, >= 10 votes model 0.6969
  model KL per fold: 0.9563, 0.9027, 1.0226, 0.9613, 0.9588

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.9514, >= 10 votes model 0.7066
  model KL per fold: 0.9709, 0.9157, 0.9588, 0.9645, 0.9472


#################### GEENN CLIPPING MEER #######################
 Extracted 17089 recordings
  fold 0: n=3418, prior KL=1.3098, model KL=0.9889
  fold 1: n=3418, prior KL=1.2853, model KL=0.9470
  fold 2: n=3418, prior KL=1.2746, model KL=0.9318
  fold 3: n=3418, prior KL=1.3090, model KL=0.9539
  fold 4: n=3417, prior KL=1.2951, model KL=0.9437

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5545
Validation log loss (hard labels): 1.2139
CV KL prior:  1.2947
CV KL model:  0.9531  (fold mean 0.9531 +- 0.0216 sd)
Gain vs prior: 26.4%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.7044

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9549, >= 10 votes model 0.6947
  model KL per fold: 0.9622, 0.9061, 1.0216, 0.9422, 0.9458

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.9471, >= 10 votes model 0.7074
  model KL per fold: 0.9716, 0.9172, 0.9588, 0.9486, 0.9396
Refitting on all selected training recordings...



############### MET SPECTOGRAM FEATURES #####################
Extracted 17089 spectrograms
Feature matrix: (17089, 360)
  fold 0: n=3418, prior KL=1.3098, model KL=0.9542
  fold 1: n=3418, prior KL=1.2853, model KL=0.9207
  fold 2: n=3418, prior KL=1.2746, model KL=0.8957
  fold 3: n=3418, prior KL=1.3090, model KL=0.9251
  fold 4: n=3417, prior KL=1.2951, model KL=0.9304

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5680
Validation log loss (hard labels): 1.1840
CV KL prior:  1.2947
CV KL model:  0.9252  (fold mean 0.9252 +- 0.0210 sd)
Gain vs prior: 28.5%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.6757

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9257, >= 10 votes model 0.6643
  model KL per fold: 0.9258, 0.8924, 0.9733, 0.9131, 0.9262

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.9227, >= 10 votes model 0.6804
  model KL per fold: 0.9378, 0.9009, 0.9217, 0.9244, 0.9288



############################## HGB MODEL IPV RF-REGRESSOR ####################################
Extracted 17089 spectrograms
Feature matrix: (17089, 360)
  fold 0: n=3418, prior KL=1.3098, model KL=0.8658
  fold 1: n=3418, prior KL=1.2853, model KL=0.8554
  fold 2: n=3418, prior KL=1.2746, model KL=0.7764
  fold 3: n=3418, prior KL=1.3090, model KL=0.8290
  fold 4: n=3417, prior KL=1.2951, model KL=0.8853

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5995
Validation log loss (hard labels): 1.0753
CV KL prior:  1.2947
CV KL model:  0.8424  (fold mean 0.8424 +- 0.0421 sd)
Gain vs prior: 34.9%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.6175

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.8450, >= 10 votes model 0.6061
  model KL per fold: 0.8446, 0.8238, 0.8542, 0.8232, 0.8796

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8390, >= 10 votes model 0.6221
  model KL per fold: 0.8304, 0.8405, 0.8101, 0.8291, 0.8845


HGB OFFICIAL PUBLIC SCORE = 0.750740
BASELINE OFFICIAL PUBLIC SCORE = 0.775028
VOTES WEGEN OFFICIAL PUBLIC SCORE = 




#################### VOTES WEGEN ####################
Extracted 17089 spectrograms
Feature matrix: (17089, 360)
  fold 0: n=3418, prior KL=1.3098, model KL=0.8777
  fold 1: n=3418, prior KL=1.2853, model KL=0.8686
  fold 2: n=3418, prior KL=1.2746, model KL=0.8199
  fold 3: n=3418, prior KL=1.3090, model KL=0.8472
  fold 4: n=3417, prior KL=1.2951, model KL=0.8725

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5846
Validation log loss (hard labels): 1.1003
CV KL prior:  1.2947
CV KL model:  0.8572  (fold mean 0.8572 +- 0.0239 sd)
Gain vs prior: 33.8%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.5520

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.8624, >= 10 votes model 0.5373
  model KL per fold: 0.8496, 0.8462, 0.9136, 0.8374, 0.8668

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8482, >= 10 votes model 0.5542
  model KL per fold: 0.8378, 0.8437, 0.8434, 0.8410, 0.8753

  



##################### MET GEWOGEN EXTRA EEG WINDOWS #############################
Extracted 19905 spectrograms
  fold 0: n=3418, prior KL=1.3098, model KL=0.8509, model KL >= 10 votes=0.5646
  fold 1: n=3418, prior KL=1.2853, model KL=0.8453, model KL >= 10 votes=0.5332
  fold 2: n=3418, prior KL=1.2746, model KL=0.7899, model KL >= 10 votes=0.4991
  fold 3: n=3418, prior KL=1.3090, model KL=0.8197, model KL >= 10 votes=0.5697
  fold 4: n=3417, prior KL=1.2951, model KL=0.8757, model KL >= 10 votes=0.5658

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5965
Validation log loss (hard labels): 1.0741
CV KL prior:  1.2947
CV KL model:  0.8363  (fold mean 0.8363 +- 0.0327 sd)
Gain vs prior: 35.4%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.5470

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.8396, >= 10 votes model 0.5291
  model KL per fold: 0.8308, 0.8190, 0.8876, 0.7882, 0.8744

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8291, >= 10 votes model 0.5501
  model KL per fold: 0.8118, 0.8166, 0.8229, 0.8109, 0.8838





###################### MET LR SYMMETRIE ###################
Feature matrix: (17089, 360)
Training windows: 17089 first + 0 extra (max 1 per EEG, >= 10 s apart); mirroring: True
  fold 0: n=3418, prior KL=1.3098, model KL=0.8492, model KL >= 10 votes=0.5475
  fold 1: n=3418, prior KL=1.2853, model KL=0.8248, model KL >= 10 votes=0.4937
  fold 2: n=3418, prior KL=1.2746, model KL=0.7804, model KL >= 10 votes=0.4870
  fold 3: n=3418, prior KL=1.3090, model KL=0.7873, model KL >= 10 votes=0.5434
  fold 4: n=3417, prior KL=1.2951, model KL=0.8455, model KL >= 10 votes=0.5381

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.6035
Validation log loss (hard labels): 1.0557
CV KL prior:  1.2947
CV KL model:  0.8174  (fold mean 0.8174 +- 0.0321 sd)
Gain vs prior: 36.9%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.5227

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.8234, >= 10 votes model 0.5008
  model KL per fold: 0.8151, 0.8068, 0.8621, 0.7848, 0.8499

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8077, >= 10 votes model 0.5203
  model KL per fold: 0.8114, 0.7916, 0.8047, 0.7779, 0.8527




###################### LOW FACTOR = 0.2 EN HIGH FACTOR = 1 #########################"
Low-vote factor: 0.2 (rows with < 10 votes)
Training windows: 17089 first + 0 extra (max 1 per EEG, >= 10 s apart); mirroring: True
  fold 0: n=3418, prior KL=1.3098, model KL=0.9430, model KL >= 10 votes=0.5233
  fold 1: n=3418, prior KL=1.2853, model KL=0.9232, model KL >= 10 votes=0.4701
  fold 2: n=3418, prior KL=1.2746, model KL=0.8907, model KL >= 10 votes=0.4603
  fold 3: n=3418, prior KL=1.3090, model KL=0.8793, model KL >= 10 votes=0.5257
  fold 4: n=3417, prior KL=1.2951, model KL=0.9232, model KL >= 10 votes=0.5053

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5614
Validation log loss (hard labels): 1.1551
CV KL prior:  1.2947
CV KL model:  0.9119  (fold mean 0.9119 +- 0.0261 sd)
Gain vs prior: 29.6%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.4979

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9145, >= 10 votes model 0.4796
  model KL per fold: 0.8734, 0.9085, 0.9844, 0.8812, 0.9261

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8953, >= 10 votes model 0.4961
  model KL per fold: 0.8974, 0.8830, 0.9062, 0.8698, 0.9203


######################## BANDPASS EN BIPOLAIRE CLIPPING #############################
Extracted 17089 spectrograms
Feature matrix: (17089, 360)
Low-vote factor: 0.2 (rows with < 10 votes)
Training windows: 17089 first + 0 extra (max 1 per EEG, >= 10 s apart); mirroring: True
  fold 0: n=3418, prior KL=1.3098, model KL=0.9508, model KL >= 10 votes=0.5215
  fold 1: n=3418, prior KL=1.2853, model KL=0.9131, model KL >= 10 votes=0.4593
  fold 2: n=3418, prior KL=1.2746, model KL=0.8884, model KL >= 10 votes=0.4502
  fold 3: n=3418, prior KL=1.3090, model KL=0.8796, model KL >= 10 votes=0.5181
  fold 4: n=3417, prior KL=1.2951, model KL=0.9288, model KL >= 10 votes=0.5043

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5574
Validation log loss (hard labels): 1.1557
CV KL prior:  1.2947
CV KL model:  0.9121  (fold mean 0.9121 +- 0.0291 sd)
Gain vs prior: 29.6%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.4917

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9147, >= 10 votes model 0.4755
  model KL per fold: 0.8885, 0.9127, 0.9869, 0.8642, 0.9235

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8948, >= 10 votes model 0.4908
  model KL per fold: 0.9074, 0.8771, 0.9066, 0.8632, 0.9197



########################### FIJNERE DELTA SPEC EN PERIODICITEIT LPD GPD ###########################
Feature matrix: (17089, 442)
Low-vote factor: 0.2 (rows with < 10 votes)
Training windows: 17089 first + 0 extra (max 1 per EEG, >= 10 s apart); mirroring: True
  fold 0: n=3418, prior KL=1.3098, model KL=0.9262, model KL >= 10 votes=0.4972
  fold 1: n=3418, prior KL=1.2853, model KL=0.8965, model KL >= 10 votes=0.4410
  fold 2: n=3418, prior KL=1.2746, model KL=0.8558, model KL >= 10 votes=0.4311
  fold 3: n=3418, prior KL=1.3090, model KL=0.8747, model KL >= 10 votes=0.4992
  fold 4: n=3417, prior KL=1.2951, model KL=0.9049, model KL >= 10 votes=0.4819

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5668
Validation log loss (hard labels): 1.1320
CV KL prior:  1.2947
CV KL model:  0.8916  (fold mean 0.8916 +- 0.0272 sd)
Gain vs prior: 31.1%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.4711

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.8929, >= 10 votes model 0.4481
  model KL per fold: 0.8651, 0.9067, 0.9416, 0.8486, 0.9033

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.8724, >= 10 votes model 0.4666
  model KL per fold: 0.8825, 0.8626, 0.8731, 0.8463, 0.8972



######################### LOW VOTE FACTOR = 0.1 ###################################
 Extracted 17089 spectrograms
Feature matrix: (17089, 442)
Low-vote factor: 0.1 (rows with < 10 votes)
Training windows: 17089 first + 0 extra (max 1 per EEG, >= 10 s apart); mirroring: True
  fold 0: n=3418, prior KL=1.3098, model KL=0.9778, model KL >= 10 votes=0.5009
  fold 1: n=3418, prior KL=1.2853, model KL=0.9551, model KL >= 10 votes=0.4459
  fold 2: n=3418, prior KL=1.2746, model KL=0.9113, model KL >= 10 votes=0.4266
  fold 3: n=3418, prior KL=1.3090, model KL=0.9126, model KL >= 10 votes=0.4973
  fold 4: n=3417, prior KL=1.2951, model KL=0.9557, model KL >= 10 votes=0.4809

Rows: 17089 from 1950 patients; 5441 rows with >= 10 votes
Validation accuracy (consensus/majority class): 0.5494
Validation log loss (hard labels): 1.1859
CV KL prior:  1.2947
CV KL model:  0.9425  (fold mean 0.9425 +- 0.0293 sd)
Gain vs prior: 27.2%
CV KL on rows with >= 10 votes: prior 0.9121, model 0.4713

On the 2000 EEGs of the --max-train 2000 run: prior 1.2818, model 0.9427, >= 10 votes model 0.4501
  model KL per fold: 0.9139, 0.9684, 0.9923, 0.8880, 0.9518

On the 5000 EEGs of the --max-train 5000 run: prior 1.2734, model 0.9193, >= 10 votes model 0.4680
  model KL per fold: 0.9303, 0.9166, 0.9231, 0.8855, 0.9409
"""