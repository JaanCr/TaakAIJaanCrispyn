import numpy as np
import pandas as pd

df = pd.read_csv(r"C:\Users\jaanc\OneDrive\Bureaublad\School\AITaak\Data\train.csv")
print(df.describe())

TARGETS = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
#print(df.describe)
#Te veel kolommen om deftig te weergeven met describe ==> shape etc printen
print(df.shape)
print(df.columns.tolist())
print(df.head(3).T) 

print(f" Aantal unieke EEG ID's: {df['eeg_id'].nunique()}")
print(f" Aantal unieke patient ID's: {df['patient_id'].nunique()}")