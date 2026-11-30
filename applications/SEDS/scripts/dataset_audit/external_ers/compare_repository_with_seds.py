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

manifest["filename_key"] = manifest["filename"].str.lower()

matches = research.merge(
    manifest,
    on="filename_key",
    how="inner",
    suffixes=("_repo", "_seds")
)

print("\n========== RECORD COUNTS ==========")
print("Research records:", len(research))
print("SEDS records:", len(manifest))

print("\n========== FILENAME MATCHES ==========")
print("Matching records:", len(matches))
print("Unique matching filenames:", matches["filename_key"].nunique())

print("\n========== SOURCE DISTRIBUTION ==========")
print(research["dataset"].value_counts())

print("\n========== MATCHES BY SOURCE ==========")
print(matches["dataset"].value_counts())

print("\n========== SOURCE AND LABEL COMPARISON ==========")

columns = [
    "filename_key",
    "dataset",
    "class",
    "origin_class",
    "source_dataset",
    "original_label",
    "target_label",
    "split"
]

print(matches[columns].head(20).to_string(index=False))

print("\n========== EXACT HASH COMPARISON ==========")
print("SEDS hashes available:", manifest["sha256"].notna().sum())
print("Repository CSV contains no image hashes.")
print("Actual repository images must be located before SHA-256 comparison.")

output = Path("reports/dataset_audit/external_ers")
output.mkdir(parents=True, exist_ok=True)

matches.to_csv(
    output / "repository_filename_matches.csv",
    index=False
)

print("\nReport saved:", output / "repository_filename_matches.csv")
