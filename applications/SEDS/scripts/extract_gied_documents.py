import zipfile
import os

archive = r"datasets/external/GIED/33139934.zip"
output = r"datasets/external/GIED/metadata"

os.makedirs(output, exist_ok=True)

with zipfile.ZipFile(archive, "r") as z:
    for name in ["Forwarding Letter.pdf", "IRB.pdf"]:
        target = os.path.join(output, name)

        with z.open(name) as source, open(target, "wb") as destination:
            destination.write(source.read())

        print(f"Extracted: {target}")

print("\nDocumentation extraction completed.")
