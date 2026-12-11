import re
from sentence_transformers import SentenceTransformer, util

def clean_pages(pages):
    print("\n========== STEP 2: CLEAN ==========")
    before = sum(len(item["text"]) for item in pages)
    cleaned_pages = []

    for item in pages:
        text = item["text"]
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
        text = text.strip()
        cleaned_pages.append({"page": item["page"], "text": text})

    after = sum(len(item["text"]) for item in cleaned_pages)
    print("Characters before cleaning:", before)
    print("Characters after cleaning :", after)
    print("Cleaning includes whitespace, standalone page numbers and blank lines.")
    return cleaned_pages

def split_text(pages, threshold=0.3, min_chars=120, max_chars=700):
    print("\n========== STEP 3: CHUNK (SEMANTIC) ==========")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = []

    for item in pages:
        sentences = re.split(r"(?<=[.!?])\s+", item["text"])
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            continue

        groups = []
        current = sentences[0]
        for i in range(1, len(sentences)):
            pair = model.encode([sentences[i - 1], sentences[i]], convert_to_tensor=True)
            similarity = float(util.cos_sim(pair[0], pair[1]).item())

            if similarity < threshold and len(current) >= min_chars:
                groups.append(current)
                current = sentences[i]
            else:
                current += " " + sentences[i]

            if len(current) >= max_chars:
                groups.append(current)
                current = ""

            if not current and i + 1 < len(sentences):
                current = sentences[i + 1]

        if current:
            groups.append(current)

        for number, group in enumerate(groups):
            chunks.append({
                "id": f"p{item['page']}_c{number:02d}",
                "page": item["page"],
                "text": group
            })

    print("Method: Semantic Chunking")
    print("Parameters: model=all-MiniLM-L6-v2, similarity_threshold=0.3, min_chars=120, max_chars=700")
    print("Number of chunks:", len(chunks))
    if chunks:
        lengths = [len(chunk["text"]) for chunk in chunks]
        print("Chunk length (characters): min", min(lengths), "| avg", round(sum(lengths)/len(lengths)), "| max", max(lengths))
        for chunk in chunks[:2]:
            print("--- Sample chunk ---")
            print("id:", chunk["id"], "| metadata: page", chunk["page"])
            print(chunk["text"][:300])
    return chunks
