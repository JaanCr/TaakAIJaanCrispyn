import numpy as np
import pandas as pd
from pathlib import Path

D = Path(r"C:\Users\jaanc\OneDrive\Bureaublad\School\AITaak\Data")          #Ai stelde voor om het via pathlib te doen
df = pd.read_csv(D / "train.csv")
print(df.describe())

TARGETS = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
#print(df.describe)
#Te veel kolommen om deftig te weergeven met describe ==> shape etc printen
print(df.shape)
print(df.columns.tolist())
print(df.head(3).T) 

print(f" Aantal unieke EEG ID's: {df['eeg_id'].nunique()}")
print(f" Aantal unieke patient ID's: {df['patient_id'].nunique()}")     #nunique ipv unique, want dan worden de NaN waarden niet meegeteld
print(f"Rijen per eeg_id: {df['eeg_id'].value_counts().describe()}")
print(f"Totale stemmen per rij: {df[TARGETS].sum(axis=1).describe()}")
print(f"Expert_consensussen aantallen: {df['expert_consensus'].value_counts()}")

#Even analyseren wat die parquet files zijn, en hoe de data er in zit.
rijen = df.iloc[0]
eeg = pd.read_parquet( D / "train_eegs" / "1000913311.parquet")    #D is pad naar de folder, dan nog binnen train_eegs gaan
print(eeg.head().T)         #In de parquet staan dus de verschillende electrode kanalen
print(f"Shape van de eeg data: {eeg.shape} en aantal seconden = {len(eeg)/200} sec")   #delen door 200, want sample freq is 200hz ==> 10000 samples is dan 50 seconden
print(eeg.columns.tolist())
print(eeg.isna().mean())   #Checken of er NaN waarden in de eeg data zitten

spectrogram = pd.read_parquet(D / "train_spectrograms" / "1000086677.parquet")
print(f"Shape van de spectogram data: {spectrogram.shape}")  #401 verschillende kolommen, enkele weergeven hieronder
#print(spectrogram.columns.tolist())
print(spectrogram.columns[:5].tolist(), spectrogram.columns[-5:].tolist())



""" Analyse van de resultaten:

Train csv heeft 106800 rijen, maar slechts 17089 unieke eeg ids en maar 1950 patienten
    ==> Er zijn dus gemiddeld 6.249634 eeg metingen per patient, mediaan is 3 per patient en er is zelfs 1 patient met 743 metingen
    In de temlate code gebeurd dit: train = train.drop_duplicates(subset="eeg_id").reset_index(drop=True)
        ==> er worden dus maar 17089 rijen gebruikt voor de training, terwijl er 106800 rijen beschikbaar zijn. 

    Elke rij in de data van train_csv met dezelfde patient is dus van dezelfde parquet van EEG / spectogram maar met een andere offset
        Offset = het begin van de volgende 10 seconden van de datameting in train

Labels:
    Gemiddeld 7.255496 stemmen, mediaan op 3 stemmingen en 25% bovenkwantiel op 13 stemmen (max op 28)
    ==> Er zijn dus veel rijen met weinig stemmen, en enkele rijen met veel stemmen ?
        REKENING MEE HOUDEN IN VERDERE ANALYSE

    EEG parquet files niet altijd 50 seconden, maar soms langer (zie kaggle discussion)

Targets: 
    Ongeveer elke target / label is evenveel voorgekomen qua stemmen (nog niet per patient geanalyseerd)

Deze specifieke parquet heeft geen NaN waarden, verdere analyse later als alle EEG's op een manier kunnen gechecked worden (hopelijk niet local want veel te veel data :/ )

Spectogram:
    400 kolommen (1tje = time), de kaggle pagina beschreef 4 regios er zijn dus 100 frequenties (eerste 0.59 en laatste 19,92 Hz) 
    300 rijeen , data op kaggle zegt 10 minuten = 600 seconden ==> spectrogram is dus per stappen van 2  seconden

    Niet alle spectogrammen zijn 600 seconden, sommige langer (zie kaggle discussion)




""" 

#Checken of de data extractie werkt, dan kan de baseline code al eens getest worden op data

from TaakAI import extract_features

set = df[df.eeg_id == 1000913311]
print(set[["eeg_sub_id", "eeg_label_offset_seconds"]+ TARGETS])

for i in set.itertuples():
    data_i = extract_features(D / "train_eegs" / f"{i.eeg_id}.parquet", i.eeg_label_offset_seconds)
    print(data_i.shape)

"""
70 waarden: 7 features ([np.mean(x), np.std(x), np.ptp(x)] en de  4 frequentiebanden) en 10 kanalen worden gebruitk in de template
Inladen werkt dus, nu nog een manier vinden om alle date niet lokaal te downloaden want 26.5 GB is te veel :(

Verder werken in KAGGLE, maar regelmatig hier de code updaten om de github pagina up te daten


ANALYSE VAN DE BASELINE GEGEVEN DOOR DE TA'S:
    De baseline code is berekend met "quick" mode (3000 training spectrograms) en "full" mode (alle training spectrograms).
    Bij quick zijn er eegs van 1163 patienten gebruikt, bij full 1950 patienten.

    Resultaten quick: Cross-validation CV KL (all EEGs): 1,2450 (prior), 1,1527 (LogReg) en 1,0750 (HGB)
                      Cross-validation CV KL (>= 10 votes): 1,1824 (prior), 1,1133 (LogReg) en 1,0783 (HGB)

    Resultaten full: Cross-validation CV KL (all EEGs): 1,2559 (Prior), 1,1128 (LogReg) en 0,9361 (HGB)
                     Cross-validation CV KL (>= 10 votes)= 1,2071 (Prior), 1,1034 (LogReg) en 0,9065 (HGB)

                     
        Voor de verschillende folds geld een gemiddelde +- 1 std: 1,113 ± 0,05 voor LogReg en 0,936 ± 0,05 voor HGB


    Analyse resultaten
        HGB (HistGradientBoosting) wint in alle vijf folds bij de full run en is dus beter dan LogReg
            Echter is dit nog lang niet optimaal, de beste score van de competitie bedroeg namelijk 0.272332
        HGB is gevoelig aan de hoeveelheid data: het ging van een 1,075 naar een 0,9361 KL score
            LogReg is minder gevoelig: van 1,153 naar 1,113

        Indien er enkel wordt gekeken naar beslissingen met meer dan 10 votes per EEG is de accuraatheid nog beter
            Het zou dus mogelijk zijn dat waarnemingen met slechts enkele votes de accuraatheid (negatief) beinvloeden
        

            
Analyse huidige template:

    Er zijn 6 doelen  / targets  meegegeven, dit zijn onder andere ook degene die in het artikel staan.
    Seizure vote (SZ), LPD vote, GPD vote, LRDA vote, GRDA vote en dan nog eens other vote 
    Ook zijn er 10 kanalen meegegeven, dit zijn de "virtuele plaatsen" waar de metingen normaal zouden geburen

    Werking feature extractor:
        .parquet file ingelezen met samplefrequentie van Fs = 200hz
        Neemt een segment van 10s in het midden van de opname van 50 seconden
        Berekent per kanaal enkele features:
            Gemiddelde .mean, standaarddeviatie .std en piek-tot-piek amplitude .ptp
        Berekent ook de energie van de verschillende banden (delta, theta, alpha, beta, zie eerste module van prof Blaschko) met PSD

        Resultaat = feature vector van 10 kanalen en 7 features = 70 features per EEG segment

    Werking build features:
        Pakt rij per rij uit de ingegeven data
        Zoekt juiste bestand in de train eegs op basis van id
        Kijkt naar welk stukje er geanalyseerd wordt van 10 s (offset)
        Roept dan extract_feaatures op op deze data en voegt alles toe aan een grote matrix

    Werking allign_probabilities:
        Zorgt ervoor dat er altijd 6 klassen zijn ookal worden er maar 5 ofzo gelezen in de data
    

"""