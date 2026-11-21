"""
OPNIEUW DATA ANLYSEREN, WANT IK HAD MAAR 1 FILE VAN SPECTOGRAM EN EEG GECONTROLEERD
HIERBIJ GEBRUIKT GEMAAKT VAN CLAUDE OM TE VRAGEN HOE EN WAT, AANGEZIEN ER OP EEN DISCUSSION STOND DAT NIET ELKE READING VAN
EEG OF SPECTOGRAM EXACT 50 OF 600 SECONDEN IS, ...
"""

# * **Deel 1 (snel):** leest alleen de *metadata* van de parquet-bestanden (kolomnamen en aantal rijen).
#   Dat is veel sneller dan alles inlezen, dus we kunnen er veel bestanden mee controleren.
# * **Deel 2 (trager):** leest een kleinere steekproef volledig in (NaN's, amplitude, tijdstappen).
# * **Deel 3 (optioneel):** sanity check van de koppeling tussen onze bipolaire ketens en de
#   spectrogramregio's (LL, RL, LP, RP).

# %%
import os
from collections import Counter
from glob import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import welch

# ---------------- instellingen ----------------
N_META = 3000     # aantal bestanden voor de snelle metadata-controle (None = alle; kan even duren)
N_DATA = 200      # aantal bestanden die we volledig inlezen
N_PAIRS = 300     # aantal EEG/spectrogram-paren voor deel 3
SEED = 0
FS = 200
EXPECTED_EEG = ["Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1", "Fz", "Cz", "Pz",
                "Fp2", "F4", "C4", "P4", "F8", "T4", "T6", "O2", "EKG"]
rng = np.random.RandomState(SEED)

CANDIDATES = ["/kaggle/input/competitions/hms-harmful-brain-activity-classification",
              "/kaggle/input/hms-harmful-brain-activity-classification"]
DATA = os.environ.get("HMS_DATA") or next((p for p in CANDIDATES if os.path.exists(f"{p}/train.csv")), None)
if DATA is None:
    DATA = os.path.dirname(sorted(glob("/kaggle/input/**/train.csv", recursive=True), key=len)[0])
print("DATA =", DATA)
train = pd.read_csv(f"{DATA}/train.csv")


def pick(ids, n):
    """Willekeurige steekproef van n ids (of alles als n None is of groter dan het aantal)."""
    ids = np.array(sorted(ids))
    return ids if n is None or n >= len(ids) else rng.choice(ids, n, replace=False)


def meta(path):
    """Kolomnamen en aantal rijen uit de parquet-metadata, zonder de data in te lezen."""
    pf = pq.ParquetFile(path)
    names = [c for c in pf.schema_arrow.names if not c.startswith("__index_level")]
    return names, pf.metadata.num_rows

# %% [markdown]
# ## Deel 1a: EEG-bestanden (alleen metadata)
# Vragen: hebben alle bestanden dezelfde 20 kolommen in dezelfde volgorde? Zijn ze allemaal 50 s lang?
# Passen alle gelabelde vensters (`offset + 50 s`) binnen het bestand? Dat laatste is nodig omdat de
# code anders een fout geeft.

# %%
eeg_ids = pick(train.eeg_id.unique(), N_META)
col_sets, n_rows = Counter(), {}
for e in eeg_ids:
    names, n = meta(f"{DATA}/train_eegs/{e}.parquet")
    col_sets[tuple(names)] += 1
    n_rows[e] = n

print(f"EEG-bestanden gecontroleerd: {len(eeg_ids)}")
print(f"Verschillende kolomsets: {len(col_sets)}")
top, cnt = col_sets.most_common(1)[0]
print(f"Meest voorkomende set ({cnt} bestanden) = verwachte 19 EEG + EKG, zelfde volgorde? {list(top) == EXPECTED_EEG}")
if len(col_sets) > 1:
    for s, c in col_sets.most_common()[1:4]:
        print("  afwijkende set:", c, "bestanden, verschil:", set(s) ^ set(EXPECTED_EEG))

secs = pd.Series(n_rows) / FS
print("\nLengte in seconden:\n", secs.describe().round(1).to_string())
print(f"Aandeel bestanden van exact 50 s: {(secs == 50).mean():.1%}")

sub = train[train.eeg_id.isin(n_rows)]
fits = (sub.eeg_label_offset_seconds + 50) * FS <= sub.eeg_id.map(n_rows)
print(f"Gelabelde vensters die binnen het bestand passen: {fits.mean():.2%} ({(~fits).sum()} van {len(fits)} niet)")

# %% [markdown]
# ## Deel 1b: spectrogrambestanden (alleen metadata)
# Vragen: zijn er altijd 400 kolommen `<regio>_<frequentie>` plus `time`? Altijd dezelfde 4 regio's en
# dezelfde 100 frequenties per regio? Hoeveel rijen (verwacht: 300 = 10 minuten)?

# %%
spec_ids = pick(train.spectrogram_id.unique(), N_META)
col_sets, n_rows = Counter(), {}
for s in spec_ids:
    names, n = meta(f"{DATA}/train_spectrograms/{s}.parquet")
    col_sets[tuple(names)] += 1
    n_rows[s] = n

print(f"Spectrogrammen gecontroleerd: {len(spec_ids)}")
print(f"Verschillende kolomsets: {len(col_sets)}")
top, cnt = col_sets.most_common(1)[0]
data_cols = [c for c in top if c != "time"]
regions = Counter(c.split("_")[0] for c in data_cols)
freqs = {r: [float(c.split("_")[1]) for c in data_cols if c.startswith(r + "_")] for r in regions}
print(f"Meest voorkomende set ({cnt} bestanden): {len(top)} kolommen, eerste kolom = {top[0]!r}")
print("Aantal frequentiekolommen per regio:", dict(regions))
print("Zelfde frequenties in alle regio's?", len({tuple(v) for v in freqs.values()}) == 1)
f0 = next(iter(freqs.values()))
print(f"Frequentiebereik: {min(f0)} tot {max(f0)} Hz, stap ~{np.median(np.diff(f0)):.3f} Hz")

rows = pd.Series(n_rows)
print("\nAantal rijen per spectrogram:\n", rows.describe().round(1).to_string())
print(f"Aandeel spectrogrammen met exact 300 rijen: {(rows == 300).mean():.1%}")

# %% [markdown]
# ## Deel 2: een steekproef volledig inlezen
# * EEG: ontbrekende waarden, extreme waarden (de template kapt af op +-1000), en hoe sterk de amplitude
#   verschilt **tussen opnames** en **tussen kanalen binnen een opname**.
# * Spectrogram: tijdstap, ontbrekende waarden, en of een venster `time in [offset, offset + 600)` echt 300 rijen geeft.

# %%
eeg_cols = [c for c in EXPECTED_EEG if c != "EKG"]
stats = []
for e in pick(train.eeg_id.unique(), N_DATA):
    f = pd.read_parquet(f"{DATA}/train_eegs/{e}.parquet")
    x = f[[c for c in eeg_cols if c in f.columns]].to_numpy(dtype=float)
    sd = np.nanstd(x, axis=0)
    stats.append({"nan_%": 100 * np.isnan(x).mean(), "max_abs": np.nanmax(np.abs(x)),
                  "median_std": np.median(sd), "std_max/min": sd.max() / max(sd.min(), 1e-9),
                  "ekg_std": np.nanstd(f["EKG"]) if "EKG" in f else np.nan})
st = pd.DataFrame(stats)
print(f"EEG-bestanden ingelezen: {len(st)}")
print(f"Bestanden met minstens 1 NaN in de EEG-kanalen: {(st['nan_%'] > 0).mean():.1%} | gemiddeld NaN-%: {st['nan_%'].mean():.2f}")
print(f"Bestanden met waarden boven |1000|: {(st['max_abs'] > 1000).mean():.1%}")
print("\nTYPISCHE AMPLITUDE (mediane std over de kanalen), spreiding TUSSEN opnames:")
print(st["median_std"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(1).to_string())
print("\nVerhouding grootste/kleinste kanaal-std BINNEN een opname:")
print(st["std_max/min"].quantile([0.05, 0.5, 0.95]).round(1).to_string())
print(f"\nEKG-std (mediaan) = {st['ekg_std'].median():.0f} tegenover EEG-std (mediaan) = {st['median_std'].median():.1f}")

sp = []
for s in pick(train.spectrogram_id.unique(), N_DATA):
    f = pd.read_parquet(f"{DATA}/train_spectrograms/{s}.parquet")
    t = f["time"].to_numpy()
    v = f.drop(columns="time").to_numpy(dtype=float)
    d = np.unique(np.round(np.diff(t), 3))
    soffs = train.loc[train.spectrogram_id == s, "spectrogram_label_offset_seconds"].unique()
    counts = [int(((t >= o) & (t < o + 600)).sum()) for o in soffs]
    sp.append({"stappen": tuple(float(v) for v in d[:3]), "nan_%": 100 * np.isnan(v).mean(),
               "lege_rijen_%": 100 * np.isnan(v).all(axis=1).mean(), "venster_min": min(counts), "venster_max": max(counts)})
sp = pd.DataFrame(sp)
print(f"\nSpectrogrammen ingelezen: {len(sp)}")
print("Tijdstap tussen rijen (s):", Counter(sp["stappen"]).most_common(3))
print(f"Spectrogrammen met NaN's: {(sp['nan_%'] > 0).mean():.1%} | met volledig lege rijen: {(sp['lege_rijen_%'] > 0).mean():.1%}")
print("Aantal rijen in het 10-minutenvenster (kleinste per spectrogram):\n", sp["venster_min"].describe().round(1).to_string())
print(f"Vensters met exact 300 rijen: {((sp['venster_min'] == 300) & (sp['venster_max'] == 300)).mean():.1%}")

# %% [markdown]
# ## Deel 3 (optioneel): kloppen onze bipolaire ketens met de spectrogramregio's?
# We nemen aan dat LL = Fp1-F7, F7-T3, T3-T5, T5-O1 (enz.). Dat is een aanname die we niet uit de data kenden.
# Test: per EEG berekenen we (a) uit de ruwe EEG het vermogen per keten en (b) uit het spectrogram het vermogen per regio,
# in dezelfde centrale 10 s. We vergelijken het **verschil links-rechts** (dat haalt het algemene amplitudeniveau
# weg). Als de koppeling klopt, moet de correlatie tussen beide positief en duidelijk zijn, vooral op de diagonaal.
# Negatief betekent dat links en rechts verwisseld zijn. Dit is een sanity check en geen bewijs.

# %%
CHAINS = {
    "LL": [("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1")],
    "LP": [("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1")],
    "RP": [("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")],
    "RL": [("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2")],
}
cand = train.drop_duplicates("eeg_id")
cand = cand.sample(min(N_PAIRS, len(cand)), random_state=SEED)
out = []
for r in cand.itertuples():
    try:
        eeg = pd.read_parquet(f"{DATA}/train_eegs/{r.eeg_id}.parquet")
        spec = pd.read_parquet(f"{DATA}/train_spectrograms/{r.spectrogram_id}.parquet")
    except Exception:
        continue
    s0 = int(round((r.eeg_label_offset_seconds + 20) * FS))
    seg = eeg.iloc[s0:s0 + 10 * FS]
    w = spec[(spec["time"] >= r.spectrogram_label_offset_seconds) & (spec["time"] < r.spectrogram_label_offset_seconds + 600)]
    if len(seg) < 10 * FS or len(w) < 30:
        continue
    c0 = len(w) // 2
    centre = w.iloc[c0 - 5:c0 + 5]
    row = {}
    for reg, chain in CHAINS.items():
        x = np.nan_to_num(np.stack([seg[a].to_numpy(float) - seg[b].to_numpy(float) for a, b in chain], axis=1))
        fr, p = welch(x, fs=FS, nperseg=1000, axis=0)
        m = (fr >= 0.5) & (fr < 20)
        row[f"eeg_{reg}"] = np.log(p[m].sum(axis=0).mean() + 1e-6)
        cols = [c for c in spec.columns if c.startswith(reg + "_")]
        row[f"spec_{reg}"] = np.log(np.nanmean(centre[cols].to_numpy(dtype=float)) + 1e-6)
    out.append(row)
P = pd.DataFrame(out).dropna()
print("Geldige EEG/spectrogram-paren:", len(P))
E = pd.DataFrame({"eeg_lateraal": P.eeg_LL - P.eeg_RL, "eeg_parasagittaal": P.eeg_LP - P.eeg_RP})
S = pd.DataFrame({"spec_lateraal": P.spec_LL - P.spec_RL, "spec_parasagittaal": P.spec_LP - P.spec_RP})
print("\nCorrelatie links-rechts-verschil (rijen = spectrogram, kolommen = eigen EEG-ketens):")
print(pd.DataFrame({e: [np.corrcoef(S[s], E[e])[0, 1] for s in S] for e in E}, index=S.columns).round(2).to_string())



"""
RESULTS:
DATA = /kaggle/input/competitions/hms-harmful-brain-activity-classification
EEG-bestanden gecontroleerd: 3000
Verschillende kolomsets: 1
Meest voorkomende set (3000 bestanden) = verwachte 19 EEG + EKG, zelfde volgorde? True

Lengte in seconden:
 count    3000.0
mean       80.9
std        99.0
min        50.0
25%        50.0
50%        58.0
75%        84.0
max      3422.0
Aandeel bestanden van exact 50 s: 36.3%
Gelabelde vensters die binnen het bestand passen: 100.00% (0 van 19140 niet)
Spectrogrammen gecontroleerd: 3000
Verschillende kolomsets: 1
Meest voorkomende set (3000 bestanden): 401 kolommen, eerste kolom = 'time'
Aantal frequentiekolommen per regio: {'LL': 100, 'RL': 100, 'LP': 100, 'RP': 100}
Zelfde frequenties in alle regio's? True
Frequentiebereik: 0.59 tot 19.92 Hz, stap ~0.200 Hz

Aantal rijen per spectrogram:
 count    3000.0
mean      385.8
std       232.5
min       300.0
25%       301.0
50%       311.0
75%       356.0
max      4426.0
Aandeel spectrogrammen met exact 300 rijen: 21.3%
EEG-bestanden ingelezen: 200
Bestanden met minstens 1 NaN in de EEG-kanalen: 6.5% | gemiddeld NaN-%: 0.17
Bestanden met waarden boven |1000|: 38.5%

TYPISCHE AMPLITUDE (mediane std over de kanalen), spreiding TUSSEN opnames:
0.05      18.8
0.25      27.6
0.50      39.6
0.75      80.8
0.95    3777.1

Verhouding grootste/kleinste kanaal-std BINNEN een opname:
0.05     1.1
0.50     3.9
0.95    35.1

EKG-std (mediaan) = 92 tegenover EEG-std (mediaan) = 39.6

Spectrogrammen ingelezen: 200
Tijdstap tussen rijen (s): [((2.0,), 200)]
Spectrogrammen met NaN's: 5.5% | met volledig lege rijen: 5.5%
Aantal rijen in het 10-minutenvenster (kleinste per spectrogram):
 count    200.0
mean     300.0
std        0.0
min      300.0
25%      300.0
50%      300.0
75%      300.0
max      300.0
Vensters met exact 300 rijen: 100.0%
Geldige EEG/spectrogram-paren: 300

Correlatie links-rechts-verschil (rijen = spectrogram, kolommen = eigen EEG-ketens):
                    eeg_lateraal  eeg_parasagittaal
spec_lateraal               0.94               0.51
spec_parasagittaal          0.55               0.97
"""