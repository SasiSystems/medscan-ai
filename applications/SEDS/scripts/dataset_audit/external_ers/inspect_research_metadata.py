import pandas as pd
from pathlib import Path

base = Path("research/SSL-Esophagitis-Detection/esodetector/data")

train = pd.read_csv(base / "train_val.csv")
test = pd.read_csv(base / "test.csv")

train["split"] = "train_val"
test["split"] = "test"

df = pd.concat([train, test], ignore_index=True)

print("\n========== DATASET SUMMARY ==========")
print("Total records:", len(df))
print("Unique image paths:", df["image"].nunique())
print("Unique patient IDs:", df["patient_id"].nunique())

print("\n========== SOURCE DISTRIBUTION ==========")
print(pd.crosstab(df["dataset"], df["split"]))

print("\n========== CLASS DISTRIBUTION ==========")
print(pd.crosstab(df["class"], df["split"]))

print("\n========== ORIGINAL CLASS DISTRIBUTION ==========")
print(pd.crosstab(df["origin_class"], df["dataset"]))

print("\n========== FOLD DISTRIBUTION ==========")
print(pd.crosstab(df["fold"], df["split"]))

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== PATIENT OVERLAP ==========")
train_patients = set(train["patient_id"].dropna())
test_patients = set(test["patient_id"].dropna())

overlap = train_patients & test_patients

print("Train/validation patients:", len(train_patients))
print("Test patients:", len(test_patients))
print("Overlapping patient IDs:", len(overlap))
