import json
from datetime import date

report = {
    "dataset": "GIED: Gastrointestinal Endoscopy Dataset",
    "repository": "Figshare",
    "doi": "10.6084/m9.figshare.33139934.v1",
    "release_date": "2026-08-02",
    "license": "CC BY 4.0",
    "total_images": 7499,
    "classes": {
        "Polyp Normal": 3565,
        "Gerd Normal": 1132,
        "Gerd": 996,
        "Polyp": 959,
        "Spot": 445,
        "Cancer": 402
    },
    "sha256_audit": {
        "unique_images": 7478,
        "duplicate_groups": 21,
        "excess_copies": 21,
        "cross_class_duplicate_groups": 6,
        "exact_matches_with_SEDS": 0
    },
    "visual_review": {
        "groups_reviewed": 6,
        "label_conflicts_resolved": 0,
        "decision": "Keep all conflicts unresolved pending authoritative review"
    },
    "publication_status": "NLM catalog reports no associated publication",
    "clinical_mapping": "Not compatible with current SEDS seven-class labels",
    "integration_decision": "Do not merge into SEDS training dataset",
    "recommended_use": "Separate auxiliary gastrointestinal research only",
    "audit_date": str(date.today())
}

output = (
    "datasets/external/GIED/audit/"
    "gied_research_audit_summary.json"
)

with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("GIED research audit summary saved:")
print(output)
