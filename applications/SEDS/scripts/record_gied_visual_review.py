import csv
import os

output = (
    r"datasets/external/GIED/audit/"
    r"cross_class_review_findings.csv"
)

os.makedirs(os.path.dirname(output), exist_ok=True)

rows = [
    [1, "Gerd", "Gerd Normal", "Identical", "Unresolved"],
    [2, "Gerd Normal", "Polyp Normal", "Identical", "Unresolved"],
    [3, "Polyp", "Spot", "Identical", "Unresolved"],
    [4, "Polyp Normal", "Spot", "Identical", "Unresolved"],
    [5, "Polyp Normal", "Spot", "Identical", "Unresolved"],
    [6, "Polyp Normal", "Spot", "Identical", "Unresolved"],
]

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "duplicate_group",
        "class_1",
        "class_2",
        "visual_observation",
        "label_resolution"
    ])

    writer.writerows(rows)

print("Cross-class review report created:")
print(output)
print("Groups documented:", len(rows))
print("All label conflicts remain unresolved.")
