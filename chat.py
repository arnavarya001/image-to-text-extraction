from load import load_pdf, load_images
from split import clean_pages, split_text
from embed import create_embeddings
from retrieve import build_bm25, retrieve, answer_question
from evaluate import evaluate
import os
import time

PDF_PATH = "data/The_Bhagavad_Gita.pdf"

def main():
    start = time.time()
    print("Loading Bhagavad Gita... please wait")

    if os.path.exists(PDF_PATH):
        pages = load_pdf(PDF_PATH)
    else:
        image_exts = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")
        image_paths = sorted(
            os.path.join("data", f)
            for f in os.listdir("data")
            if f.lower().endswith(image_exts)
        ) if os.path.isdir("data") else []
        if not image_paths:
            print("No PDF or images found in the data folder.")
            return
        pages = load_images(image_paths)
    pages = clean_pages(pages)
    chunks = split_text(pages)

    if not chunks:
        print("No text was extracted. Check your PDF and Tesseract installation.")
        return

    model, collection = create_embeddings(chunks)
    bm25 = build_bm25(chunks)

    print("\n========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    question = "What does Krishna teach Arjuna?"
    results = retrieve(question, chunks, model, collection, bm25, 3, True)
    print("Question:", question)
    print("Rank | Chunk id | Page | RRF score")
    for rank, result in enumerate(results, start=1):
        print(rank, "|", result["id"], "|", result["page"], "|", round(result["score"], 4))

    print("\n========== STEP 7: ANSWERS ==========")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ["exit", "quit"]:
            break
        if not question:
            continue

        results = retrieve(question, chunks, model, collection, bm25, 3, True)
        answer, refused = answer_question(question, results)
        print("\nBot:", answer)
        print("Refused:", "YES" if refused else "NO")
        print("Sources:", ", ".join(item["id"] for item in results))

    evaluate(chunks, model, collection, bm25)
    print("\n========== RUN COMPLETE ==========")
    print("Time taken:", round(time.time() - start, 2), "seconds")

if __name__ == "__main__":
    main()
