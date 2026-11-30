import zipfile
import os

outer = r"datasets/external/GIED/33139934.zip"
target = r"datasets/external/GIED/original/GIED_Gestrology_Dataset.zip"

with zipfile.ZipFile(outer, "r") as z:
    with z.open("GIED_Gestrology_Dataset.zip") as source:
        with open(target, "wb") as destination:
            while True:
                chunk = source.read(8 * 1024 * 1024)
                if not chunk:
                    break
                destination.write(chunk)

print("Nested archive extracted successfully.")
print("Size: {:.2f} GB".format(os.path.getsize(target) / (1024**3)))
