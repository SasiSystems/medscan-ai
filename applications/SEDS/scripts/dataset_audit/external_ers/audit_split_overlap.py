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

matched = research.merge(
    manifest,
    on="filename_key",
    how="inner",
    suffixes=("_repo", "_seds")
)

matched["repository_partition"] = matched["fold"].apply(
    lambda x: "repository_test" if x == -1 else "repository_train_val"
)

print("\n========== SEDS VS REPOSITORY SPLITS ==========")

print(pd.crosstab(
    matched["split"],
    matched["repository_partition"],
    margins=True
))

print("\n========== SEDS SPLIT VS REPOSITORY FOLD ==========")

print(pd.crosstab(
    matched["split"],
    matched["fold"]
))

print("\n========== PATIENT DISTRIBUTION ==========")

print(pd.crosstab(
    matched["split"],
    matched["patient_id"].nunique()
))

print("\n========== PATIENT OVERLAP BETWEEN SEDS SPLITS ==========")

for split_a in ["train", "val", "test"]:
    patients_a = set(
        matched.loc[matched["split"] == split_a, "patient_id"]
    )

    for split_b in ["train", "val", "test"]:
        if split_a < split_b:
            patients_b = set(
                matched.loc[matched["split"] == split_b, "patient_id"]
            )

            print(
                f"{split_a} vs {split_b}:",
                len(patients_a & patients_b),
                "overlapping patient IDs"
            )

output = Path("reports/dataset_audit/external_ers")
output.mkdir(parents=True, exist_ok=True)

matched.to_csv(
    output / "seds_repository_split_comparison.csv",
    index=False
)

print("\nReport saved successfully.")
