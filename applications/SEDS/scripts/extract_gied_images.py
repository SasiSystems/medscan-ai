import zipfile
from pathlib import Path

archive = Path(
    "datasets/external/GIED/original/GIED_Gestrology_Dataset.zip"
)

destination = Path(
    "datasets/external/GIED/extracted"
)

destination.mkdir(parents=True, exist_ok=True)

print("Starting GIED extraction...")
print("Archive:", archive)
print("Destination:", destination)

with zipfile.ZipFile(archive, "r") as z:
    bad_file = z.testzip()

    if bad_file:
        raise RuntimeError(f"Corrupted archive member: {bad_file}")

    members = z.infolist()

    for index, member in enumerate(members, start=1):
        target = (destination / member.filename).resolve()

        if not target.is_relative_to(destination.resolve()):
            raise RuntimeError(
                f"Unsafe archive path: {member.filename}"
            )

        z.extract(member, destination)

        if index % 500 == 0:
            print(f"Extracted {index}/{len(members)} entries")

print("\nEXTRACTION COMPLETED")
print("Total archive entries:", len(members))
print("Destination:", destination)
