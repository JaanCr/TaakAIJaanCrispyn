"""HMS EEG classification: simple scikit-learn teaching baseline.

Run in a Kaggle notebook with the HMS competition dataset attached, or locally:
    python hms_sklearn_starter.py --data-dir /path/to/hms-harmful-brain-activity-classification

Requires: numpy, pandas, scipy, scikit-learn, pyarrow.
This is a teaching baseline, not a competitive Kaggle solution.
"""
import argparse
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
            window[:, j] = np.clip(x, -1000, 1000)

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
"""