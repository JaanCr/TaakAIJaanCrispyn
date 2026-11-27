import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold #Juist zoals de baseline K-fold gaan gebruiken
from joblib import Parallel, delayed    # parallell reading zodat alle eeg's tesamen sneller gelezen kunnen worden
from scipy.signal import butter, sosfiltfilt, welch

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
# Delta band van de spectrogrammen ook opsplitsen in 4 banden, net zoals bij de EEG features (gaf daar grote winst)
SPEC_BANDS = {"0.5-1Hz": (0.5, 1), "1-2Hz": (1, 2), "2-3Hz": (2, 3), "3-4Hz": (3, 4),
              "theta": (4, 8), "alpha": (8, 13), "beta": (13, 20)}
HIGH_VOTES = 10     # Rijen met dit aantal stemmen zullen meer door wegen
BANDPASS_SOS = butter(4, [0.5, 20.0], btype="bandpass", fs=FS, output="sos")
BANDPASS_CLIP = 1024.0
# Periodiciteit: autocorrelatie bekijken bij vertragingen van 0.25 tot 2 s (= herhaling aan 0.5 tot 4 Hz)
PERIOD_LAGS = (int(0.25 * FS), int(2.0 * FS))
N_FOLDS = 5



# Genormaliseerde autocorrelatie van een signaal (via FFT), voor vertragingen 0 tot max_lag samples
# Waarde 1 bij vertraging 0, dicht bij 1 bij een vertraging waarop het signaal zich herhaalt
def autocorrelation(x, max_lag):
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * len(x))
    r = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    return r / r[0] if r[0] > 0 else np.zeros(max_lag + 1)


# Bandpass True geeft filtering van 0.5 to 20 HZ over volledige 50 seconden, later de centrale 10 er uit knippen
def extract_features(eeg_path, offset_seconds=0.0, bandpass=False):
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
    acf = {(r, w): [] for r in REGIONS for w in ("10s", "50s")}   # autocorrelaties per regio en per window

    for i, (a, b) in enumerate(BIPOLAR):
        x = segment[:, col[a]] - segment[:, col[b]]
        x50 = context[:, col[a]] - context[:, col[b]]
        if bandpass:  # Hier de filtering uitvoeren en dan verder zoals voortaan
            x50 = np.clip(sosfiltfilt(BANDPASS_SOS, x50), -BANDPASS_CLIP, BANDPASS_CLIP)
            x = x50[20 * FS:30 * FS]
        features.extend([np.mean(x), np.std(x), np.ptp(x)])
        frequencies, psd = welch(x, fs=FS, nperseg=min(800, len(x)))    #800 samples = 4 s segmenten -> 0.25 Hz Tussen frequency bins, want anders zou er maar 1 zitten in de eerste subband van delta
        for low, high in BANDS:
            mask = (frequencies >= low) & (frequencies < high)
            features.append(np.log1p(np.sum(psd[mask])))

        #Hetzelfde doen als bij de 10 seconden windows maar dan voor de 50 seconden windows
        frequencies, psd = welch(x50, fs=FS, nperseg=800)
        for low, high in BANDS:
            mask = (frequencies >= low) & (frequencies < high)
            context_features.append(np.log1p(np.sum(psd[mask])))

        # Periodiciteit: autocorrelatie van het gefilterde signaal (zonder drift en ruis), per regio verzamelen
        # BIPOLAR staat in de volgorde LL, RL, LP, RP met telkens 4 ketens, dus regio = REGIONS[i // 4]
        xf = x50 if bandpass else sosfiltfilt(BANDPASS_SOS, x50)
        acf[(REGIONS[i // 4], "10s")].append(autocorrelation(xf[20 * FS:30 * FS], PERIOD_LAGS[1]))
        acf[(REGIONS[i // 4], "50s")].append(autocorrelation(xf, PERIOD_LAGS[1]))

    # Per regio en window: gemiddelde autocorrelatie van de 4 ketens, dan enkel de echte pieken tussen 0.25 en 2 s
    # Sterkte = hoogte van de hoogste piek (hoe regelmatig)
    # Frequentie = 1 / vertraging van de EERSTE piek die minstens 90% van de hoogste haalt (hoe snel), anders zou een
    # veelvoud van de periode (bv. 2 keer de periode) gekozen kunnen worden
    period_features = []
    lags = np.arange(PERIOD_LAGS[0], PERIOD_LAGS[1] + 1)
    for r in REGIONS:
        for w in ("10s", "50s"):
            r_mean = np.mean(acf[(r, w)], axis=0)
            peaks = lags[(r_mean[lags] >= r_mean[lags - 1]) & (r_mean[lags] >= r_mean[np.minimum(lags + 1, len(r_mean) - 1)])]
            if len(peaks) == 0:
                period_features.extend([0.0, 0.0])      # geen herhaling gevonden
                continue
            strength = r_mean[peaks].max()
            first = peaks[np.argmax(r_mean[peaks] >= 0.9 * strength)]
            period_features.extend([strength, FS / first])
    return np.asarray(features + context_features + period_features, dtype=np.float32) 

 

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


#Soft labels voor een classifier, methode van in de baseline
    #Elke sample is 1x per klasse herhaald, die klasse als label meegeven en klasse stemverdeling als gewicht
    #Indien gewicht = 0 wordt deze gedropped, gewicht minimaliseren komt overeen met KL minimaliseren
def expand(X, Y):
    n, k = Y.shape
    Xr = np.repeat(X, k, axis=0)
    yr = np.tile(np.arange(k), n)
    wr = Y.reshape(-1)
    keep = wr > 0
    return Xr[keep], yr[keep], wr[keep]

def build_features(metadata, eeg_folder, is_train=True, bandpass=False):
    jobs = (delayed(extract_features)(eeg_folder / f"{row.eeg_id}.parquet",
                                      row.eeg_label_offset_seconds if is_train else 0.0, bandpass)
            for row in metadata.itertuples(index=False))
    X = Parallel(n_jobs=-1, batch_size=64, verbose=5)(jobs)
    print(f"  Extracted {len(X)} recordings")
    return np.vstack(X)

#HGB met baseline instellingen gefit op zachte labels
def fit_model(X, Y, row_weight=None, seed=42):     # seed hier wel 42, enkel aanpassen id error study
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=seed)
    Xe, ye, we = expand(X, Y)

    # 1 gewicht per trainingsrij. ELke kopie van een rij wordt proportioneel tov aantal stemmen voor die bepaalde klasse
    if row_weight is not None: 
        we = we * np.repeat(row_weight, Y.shape[1])[Y.reshape(-1) > 0]
    keep = we > 0 
    return model.fit(Xe[keep], ye[keep], sample_weight=we[keep])


# Gespiegelde elektroden en spectogrammen meegeven, deze dan ook trainen en het gewogen gemiddelde pakken van de
# standaard configuratie en de gespiegelde configuratie 
MIRROR_ELECTRODE = {"Fp1": "Fp2", "F7": "F8", "T3": "T4", "T5": "T6", "O1": "O2", "F3": "F4", "C3": "C4", "P3": "P4"}
MIRROR_ELECTRODE.update({v: k for k, v in MIRROR_ELECTRODE.items()})
MIRROR_REGION = {"LL": "RL", "RL": "LL", "LP": "RP", "RP": "LP"}


# Namen van de "nieuwe" features opstellen zodat ze gebruikt kunnen worden door andere functies
def feature_names():
    """[STEP 8] Names of the 360 features, in the order extract_features() + spectrogram_features() produce them."""
    bands = [f"{lo}-{hi}Hz" for lo, hi in BANDS]
    names = []
    for a, b in BIPOLAR:  
        names += [f"{a}-{b}_{stat}" for stat in ("mean", "std", "ptp")] + [f"{a}-{b}_{band}" for band in bands]
    names += [f"{a}-{b}_50s_{band}" for a, b in BIPOLAR for band in bands] 
    names += [f"per_{r}_{w}_{stat}" for r in REGIONS for w in ("10s", "50s") for stat in ("strength", "freq")]
    for r in REGIONS: 
        for band in SPEC_BANDS:
            names += [f"spec_{r}_{band}_{stat}" for stat in ("mean", "std", "min", "max")]
    names += [f"spec_{r}_{band}_rel" for r in REGIONS for band in SPEC_BANDS]
    for band in SPEC_BANDS:
        names += [f"spec_asym_lat_{band}", f"spec_asym_par_{band}"]
    return names


# EEG features: signaal van paar a-b wordt dat van het gespiegelde paar
# Spectogram features: regio LL <-> RL en LP <-> RP
def mirror_map():
    names = feature_names()
    position = {n: i for i, n in enumerate(names)}
    index, sign = [], []
    for n in names:
        if n.startswith("spec_asym"):
            index.append(position[n]); sign.append(-1.0)
        elif n.startswith("spec_"):
            _, r, rest = n.split("_", 2)
            index.append(position[f"spec_{MIRROR_REGION[r]}_{rest}"]); sign.append(1.0)
        elif n.startswith("per_"):     # periodiciteit per regio: LL <-> RL en LP <-> RP
            _, r, rest = n.split("_", 2)
            index.append(position[f"per_{MIRROR_REGION[r]}_{rest}"]); sign.append(1.0)
        else:
            pair, rest = n.split("_", 1)
            a, b = pair.split("-", 1)
            index.append(position[f"{MIRROR_ELECTRODE[a]}-{MIRROR_ELECTRODE[b]}_{rest}"]); sign.append(1.0)
    return np.array(index), np.array(sign)


# Gespiegelde feature-matrix 
def mirror(X):
    index, sign = mirror_map()
    return X[:, index] * sign


# Training set + gespiegeld en dan beide wegen met factor 1/2
def add_mirrored(X, Y, w):
    return np.vstack([X, mirror(X)]), np.vstack([Y, Y]), np.concatenate([w, w]) / 2


# Gemiddelde van de predictions van de features
def predict_tta(model, X, use_mirror):
    p = predict_model(model, X)
    return (p + predict_model(model, mirror(X))) / 2 if use_mirror else p


# Per rij een vermenigvuldiging doen, 1 voor HIGH_VOTES en low_factor voor low votes
def trust(n_votes, low_vote_factor):
    return np.where(n_votes >= HIGH_VOTES, 1.0, low_vote_factor)


# Aantal stemmen van het window / aantal windows gebruikt voor specifieke EEG. En dan gescaleerd zodat gewichten optellen tot aantal EEG's
def window_weights(n_votes, n_windows, n_eegs):
    w = n_votes / n_windows
    return w * (n_eegs / w.sum())


# Gelabelde windows gebruiken voor training, per EEG: volgende window start altijd min_spacing verder dan eerder window
# Maximaal max_win, indien dit 1 is zitten we bij vorige versie van de code
def select_windows(full_train, first_rows, max_win, min_spacing):
    rows = full_train[full_train["eeg_id"].isin(first_rows["eeg_id"])]
    rows = rows.sort_values(["eeg_id", "eeg_label_offset_seconds"], kind="mergesort") 
    first_index = set(first_rows["row_index"])
    keep, n_windows = [], {}
    for eeg_id, g in rows.groupby("eeg_id", sort=False):
        chosen, last = 0, None
        for idx, off in zip(g.index, g["eeg_label_offset_seconds"]):
            if chosen == max_win:
                break
            if last is None or off - last >= min_spacing:
                if last is None:
                    assert idx in first_index, "the first chosen window must be the evaluation row"
                else:
                    keep.append(idx)
                chosen, last = chosen + 1, off
        n_windows[eeg_id] = chosen
    return full_train.loc[keep].reset_index(drop=True), pd.Series(n_windows)


# Trainingsgewicht per rij = aantal votes / gemiddeld aantal votes
def vote_weights(n_votes):
    return n_votes / n_votes.mean()

#Zelfde zoals in baseline, kansen van de klasse in de volgore van de targets
def predict_model(model, X):
    p = np.zeros((len(X), len(TARGETS)))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return to_probabilities(p)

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


# Error study: willekeurige verdeling van de patienten over de verschilelende folds deze is dan anders per seed
# Patienten in willekeurige volgorde zetten en dan opdelen in 5 stukken met ongeveer evenveel EEG's
def random_patient_folds(full_train, seed, n_folds=N_FOLDS):
    eegs_per_patient = full_train.drop_duplicates(subset="eeg_id")["patient_id"].value_counts()
    order = np.random.RandomState(seed).permutation(eegs_per_patient.index.to_numpy())
    cumulative = eegs_per_patient.loc[order].cumsum().to_numpy()
    fold = np.minimum((cumulative - 1) * n_folds // cumulative[-1], n_folds - 1)
    return pd.Series(fold, index=order)

def main():
    parser = argparse.ArgumentParser()
    kaggle_paths = [Path("/kaggle/input/competitions/hms-harmful-brain-activity-classification"),   
                    Path("/kaggle/input/hms-harmful-brain-activity-classification")]
    parser.add_argument("--data-dir", type=Path,
                        default=next((p for p in kaggle_paths if (p / "train.csv").exists()), kaggle_paths[0]))     #Aangezien soms de paden niet werken
    parser.add_argument("--max-train", type=int, default= 0, help="Limit examples for a quick classroom run; 0 uses all rows")  #Default = 0 zorgt voor alle data
    parser.add_argument("--max-win", type=int, default=1, help="Labelled windows per EEG used for training")        #Even max-win op 1 zetten, meerdere windows had amper invloed
    parser.add_argument("--min-spacing", type=float, default=10.0, help="Minimum seconds between chosen windows")   #hier 10 seconden instellen als minimum tijd tussen 2 windows van dezelfde EEG
    parser.add_argument("--bandpass", action=argparse.BooleanOptionalAction, default=True,
                        help="Filter the bipolar EEG signals 0.5-20 Hz and clip them at +-1024 before the features")
    parser.add_argument("--low-vote-factor", type=float, default=0.2,
                        help="Multiply the weight of rows with fewer than 10 votes by this factor (0 = leave them out)")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                        help="Add left-right mirrored copies to the training data and average predictions over both")
    parser.add_argument("--error-seeds", type=int, default=5, help="Number of seeds for the error study (0 = skip)") # Error study, CV herhalen met andere seeds en fouten per klasse bekijken
    parser.add_argument("--submission", action="store_true", default=True, help="Also predict the provided test EEGs")
    args, _ = parser.parse_known_args()

    full_train = pd.read_csv(args.data_dir / "train.csv")
    folds = patient_folds(full_train)  #Folds functie oproepen in main


    # Keep one annotated window per EEG for a fast, simple starting point.
    train = full_train.drop_duplicates(subset="eeg_id").reset_index(drop=False)
    train = train.rename(columns={"index": "row_index"}) 
    if args.max_train > 0 and len(train) > args.max_train:
        train = train.sample(n=args.max_train, random_state=42).reset_index(drop=True)

    # Soft targets are the normalized expert votes; RF gaat nu werken op de soft labels
    # Harde labels enkel voor accuracy en log loss
    votes = train[TARGETS].to_numpy(dtype=float)
    soft_targets = votes / votes.sum(axis=1, keepdims=True)
    hard_targets = np.argmax(soft_targets, axis=1)
    n_votes = votes.sum(axis=1)     #Aantal expert votes per rij

    print("Extracting training EEG features...")
    print(f"Band-pass filter 0.5-20 Hz + clip +-{BANDPASS_CLIP:g}: {args.bandpass}")
    X = build_features(train, args.data_dir / "train_eegs", is_train=True, bandpass=args.bandpass)
    print("Extracting training spectrogram features...") 
    X = np.hstack([X, build_spectrogram_features(train, args.data_dir / "train_spectrograms", is_train=True)])
    print(f"Feature matrix: {X.shape}")

    # Extra gelabelde windows, ENKEL VOOR TRAINING want evaluatie gebeurt op eerste window NIET GEBRUIKT IN FINALE MODEL WANT TE LANGE COMPUTATIE TOV DE WINST
    extra, n_windows = select_windows(full_train, train, args.max_win, args.min_spacing)
    print(f"Low-vote factor: {args.low_vote_factor:g} (rows with < {HIGH_VOTES} votes)")  
    print(f"Training windows: {len(train)} first + {len(extra)} extra (max {args.max_win} per EEG, "
          f">= {args.min_spacing:g} s apart); mirroring: {args.mirror}")
    if len(extra):
        X_extra = np.hstack([build_features(extra, args.data_dir / "train_eegs", is_train=True,
                                            bandpass=args.bandpass), 
                             build_spectrogram_features(extra, args.data_dir / "train_spectrograms", is_train=True)])
    else:
        X_extra = np.zeros((0, X.shape[1]), dtype=X.dtype)
    votes_extra = extra[TARGETS].to_numpy(dtype=float).reshape(-1, len(TARGETS))
    X_all = np.vstack([X, X_extra])
    Y_all = np.vstack([soft_targets, votes_extra / votes_extra.sum(axis=1, keepdims=True)])
    n_votes_all = np.concatenate([n_votes, votes_extra.sum(axis=1)])
    n_win_all = np.concatenate([train["eeg_id"].map(n_windows), extra["eeg_id"].map(n_windows)]).astype(float)
    is_first = np.arange(len(X_all)) < len(X)

    # 5-fold cross-validation gegroepeerd per patient. Elke EEG exact 1x voorspeld door model dat patient nog niet heeft gezien
    fold = train["patient_id"].map(folds).to_numpy()
    fold_all = np.concatenate([fold, extra["patient_id"].map(folds).to_numpy()])
    oof = np.zeros_like(soft_targets)        # model predicties
    oof_prior = np.zeros_like(soft_targets)  # referentie: gemiddelde verdeling van de stemmen van de train folds
    rows = []
    hi = votes.sum(axis=1) >= HIGH_VOTES      # Voor rijen met minstens 10 votes
    for k in range(N_FOLDS):
        tr, va = fold != k, fold == k
        # HGB op de zachte labels, is RF-regressor in het andere model
        t_all = fold_all != k
        Xt, Yt = X_all[t_all], Y_all[t_all]
        trusted_votes = n_votes_all[t_all] * trust(n_votes_all[t_all], args.low_vote_factor)
        wt = window_weights(trusted_votes, n_win_all[t_all], (t_all & is_first).sum()) 
        if args.mirror:
            Xt, Yt, wt = add_mirrored(Xt, Yt, wt)
        model = fit_model(Xt, Yt, wt)
        oof[va] = predict_tta(model, X[va], args.mirror)
        oof_prior[va] = soft_targets[tr].mean(axis=0)
        rows.append({"fold": k, "n_val": int(va.sum()),
                     "kl_prior": kl_div(soft_targets[va], oof_prior[va]),
                     "kl_model": kl_div(soft_targets[va], oof[va]),
                     "accuracy": accuracy_score(hard_targets[va], oof[va].argmax(axis=1)),
                     "kl_model_hi": kl_div(soft_targets[va & hi], oof[va & hi])})
        print(f"  fold {k}: n={rows[-1]['n_val']}, prior KL={rows[-1]['kl_prior']:.4f}, "
              f"model KL={rows[-1]['kl_model']:.4f}, model KL >= 10 votes={rows[-1]['kl_model_hi']:.4f}")
    per_fold = pd.DataFrame(rows)

    # van alles printen van alle folds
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

    # Error study eerste deel: fouten per klasse met rijen >= N_VOTES
    if args.error_seeds > 0:
        names = [t.replace("_vote", "") for t in TARGETS]
        true_major, pred_major = soft_targets[hi].argmax(axis=1), oof[hi].argmax(axis=1)
        row_kl = np.sum(np.clip(soft_targets[hi], 1e-12, 1) * (np.log(np.clip(soft_targets[hi], 1e-12, 1)) - np.log(oof[hi])), axis=1)
        print("\nError study, part 1: errors per class (rows with >= 10 votes, grouped by the majority class)")
        print(f"  {'class':8s} {'rows':>5s} {'mean KL':>8s} {'share of total KL':>18s} {'majority correct':>17s}")
        for c, name in enumerate(names):
            m = true_major == c
            print(f"  {name:8s} {m.sum():5d} {row_kl[m].mean():8.4f} {row_kl[m].sum() / row_kl.sum():18.1%} {(pred_major[m] == c).mean():17.1%}")
        confusion = np.zeros((len(names), len(names)))
        np.add.at(confusion, (true_major, pred_major), 1)
        confusion = 100 * confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)   # in % per rij
        print("  Confusion matrix (rows: majority of the experts, columns: majority of the model, % per row):")
        print(pd.DataFrame(confusion, index=names, columns=names).round(1).to_string())

    # Error study tweede deel: de volledige CV herhalen met andere seeds, andere willekeurige folds en ander model-seed
    # ==> zien hoeveel de score verandert door toeval alleen, en of de winst van de stappen groter is dan de toeval
    if args.error_seeds > 0:
        print(f"\nError study, part 2: CV repeated with {args.error_seeds} seeds (random patient folds + model seed)")
        seed_rows = []
        for seed in range(1, args.error_seeds + 1):
            folds_s = random_patient_folds(full_train, seed)
            fold_s = train["patient_id"].map(folds_s).to_numpy()
            fold_all_s = np.concatenate([fold_s, extra["patient_id"].map(folds_s).to_numpy()])
            oof_s = np.zeros_like(soft_targets)
            for k in range(N_FOLDS):
                if not (fold_s == k).any():      
                    continue
                t_all = fold_all_s != k
                Xt, Yt = X_all[t_all], Y_all[t_all]
                trusted_votes = n_votes_all[t_all] * trust(n_votes_all[t_all], args.low_vote_factor)
                wt = window_weights(trusted_votes, n_win_all[t_all], (t_all & is_first).sum())
                if args.mirror:
                    Xt, Yt, wt = add_mirrored(Xt, Yt, wt)
                model_s = fit_model(Xt, Yt, wt, seed=seed)
                oof_s[fold_s == k] = predict_tta(model_s, X[fold_s == k], args.mirror)
            seed_rows.append({"seed": seed, "kl_all": kl_div(soft_targets, oof_s), "kl_hi": kl_div(soft_targets[hi], oof_s[hi])})
            print(f"  seed {seed}: CV KL {seed_rows[-1]['kl_all']:.4f}, >= 10 votes {seed_rows[-1]['kl_hi']:.4f}")
        seeds = pd.DataFrame(seed_rows)
        print(f"  Mean +- sd over {len(seeds)} seeds: CV KL {seeds.kl_all.mean():.4f} +- {seeds.kl_all.std():.4f}, "
              f">= 10 votes {seeds.kl_hi.mean():.4f} +- {seeds.kl_hi.std():.4f} "
              f"(range {seeds.kl_hi.min():.4f} - {seeds.kl_hi.max():.4f})")

    if args.submission:
        print("Refitting on all selected training recordings...")
        trusted_votes = n_votes_all * trust(n_votes_all, args.low_vote_factor)
        Xt, Yt, wt = X_all, Y_all, window_weights(trusted_votes, n_win_all, len(X))
        if args.mirror:
            Xt, Yt, wt = add_mirrored(Xt, Yt, wt) 
        model = fit_model(Xt, Yt, wt)
        test = pd.read_csv(args.data_dir / "test.csv")
        print("Extracting test EEG features...")
        X_test = build_features(test, args.data_dir / "test_eegs", is_train=False, bandpass=args.bandpass)
        X_test = np.hstack([X_test, build_spectrogram_features( 
            test, args.data_dir / "test_spectrograms", is_train=False)])
        pred = predict_tta(model, X_test, args.mirror)  
        submission = pd.DataFrame(pred, columns=TARGETS)
        submission.insert(0, "eeg_id", test["eeg_id"].to_numpy())
        submission.to_csv("submission.csv", index=False)
        print("Saved submission.csv")


if __name__ == "__main__":
    main()
