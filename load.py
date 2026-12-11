import fitz
import pytesseract
from PIL import Image
import io

def load_pdf(pdf_path):
    document = fitz.open(pdf_path)
    pages = []

    print("\n========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    print("File:", pdf_path)
    print("Pages loaded:", len(document))
    print("Page | Text layer chars | Images | OCR chars | Method")

    for page_number, page in enumerate(document, start=1):
        text_layer = page.get_text().strip()
        image_count = len(page.get_images(full=True))

        # Render each page as an image and read it with Tesseract.
        pix = page.get_pixmap(dpi=300)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        ocr_text = pytesseract.image_to_string(image)

        # Use OCR for scanned pages. Use the text layer if OCR is empty.
        if ocr_text.strip():
            text = ocr_text
            method = "OCR (Tesseract, 300 dpi)"
        else:
            text = text_layer
            method = "PDF text layer"

        pages.append({"page": page_number, "text": text})
        print(f"{page_number:<4} | {len(text_layer):<16} | {image_count:<6} | {len(ocr_text):<9} | {method}")

    print("Total characters:", sum(len(item["text"]) for item in pages))
    return pages

def load_images(image_paths):
    pages = []

    print("\n========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    print("Files:", len(image_paths))
    print("Page | File | OCR chars | Method")

    for page_number, path in enumerate(image_paths, start=1):
        ocr_text = pytesseract.image_to_string(Image.open(path))
        pages.append({"page": page_number, "text": ocr_text})
        print(f"{page_number:<4} | {path} | {len(ocr_text):<9} | OCR (Tesseract)")

    print("Total characters:", sum(len(item["text"]) for item in pages))
    return pages
