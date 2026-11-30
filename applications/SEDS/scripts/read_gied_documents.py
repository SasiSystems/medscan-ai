import os

documents = [
    r"datasets/external/GIED/metadata/Forwarding Letter.pdf",
    r"datasets/external/GIED/metadata/IRB.pdf"
]

try:
    import fitz
except ImportError:
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

if fitz is None and PdfReader is None:
    print("Neither PyMuPDF nor pypdf is installed.")
    print("Run: pip install pymupdf")
    raise SystemExit(1)

output = r"datasets/external/GIED/metadata/gied_document_text.txt"

with open(output, "w", encoding="utf-8") as result:
    for path in documents:
        result.write("\n" + "=" * 80 + "\n")
        result.write(os.path.basename(path) + "\n")
        result.write("=" * 80 + "\n\n")

        if fitz:
            pdf = fitz.open(path)
            for page_number, page in enumerate(pdf, 1):
                result.write(f"\n--- PAGE {page_number} ---\n")
                result.write(page.get_text())
            pdf.close()
        else:
            pdf = PdfReader(path)
            for page_number, page in enumerate(pdf.pages, 1):
                result.write(f"\n--- PAGE {page_number} ---\n")
                result.write(page.extract_text() or "[No extractable text]")

print(f"Text extraction completed: {output}")

with open(output, "r", encoding="utf-8") as f:
    print(f.read())
