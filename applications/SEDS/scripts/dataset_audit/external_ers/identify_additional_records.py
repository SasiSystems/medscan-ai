import pandas as pd
from pathlib import Path

repo_dir = Path("research/SSL-Esophagitis-Detection/esodetector/data")
manifest_path = Path("datasets/seds_integrated/integration_manifest.csv")

train = pd.read_csv(repo_dir / "train_val.csv")
test = pd.read_csv(repo_dir / "test.csv")
research = pd.concat([train, test], ignore_index=True)

manifest = pd.read_csv(manifest_path)

research["filename_key"] = research["image"].apply(
    lambda x: Path(str(x)).name.lower()
)

manifest_keys = set(manifest["filename"].str.lower())

research["already_in_seds"] = research["filename_key"].isin(
    manifest_keys
)

additional = research[~research["already_in_seds"]].copy()

print("\n========== ADDITIONAL RECORDS ==========")
print("Total repository records:", len(research))
print("Already represented in SEDS:", research["already_in_seds"].sum())
print("Additional records:", len(additional))

print("\n========== ADDITIONAL RECORDS BY SOURCE ==========")
print(additional["dataset"].value_counts())

print("\n========== ADDITIONAL RECORDS BY CLASS ==========")
print(additional["class"].value_counts())

print("\n========== ORIGINAL LABELS BY SOURCE ==========")
print(pd.crosstab(
    additional["dataset"],
    additional["origin_class"]
).to_string())

print("\n========== ADDITIONAL TRAIN/TEST DISTRIBUTION ==========")
additional["repository_partition"] = additional["fold"].apply(
    lambda x: "test" if x == -1 else "train_val"
)

print(pd.crosstab(
    additional["dataset"],
    additional["repository_partition"]
))

output = Path("reports/dataset_audit/external_ers")
output.mkdir(parents=True, exist_ok=True)

additional.to_csv(
    output / "additional_repository_records.csv",
    index=False
)

print("\nSaved: additional_repository_records.csv")
