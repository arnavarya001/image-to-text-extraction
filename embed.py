from sentence_transformers import SentenceTransformer
import chromadb

def create_embeddings(chunks):
    print("\n========== STEP 4: EMBED ==========")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(texts, convert_to_numpy=True).tolist()

    print("Model: sentence-transformers/all-MiniLM-L6-v2 (SBERT)")
    print("Embedding dimension:", len(vectors[0]) if vectors else 0)
    print("Vectors created:", len(vectors))

    print("\n========== STEP 5: VECTOR STORE ==========")
    client = chromadb.Client()
    try:
        client.delete_collection("gita_pages")
    except Exception:
        pass
    collection = client.create_collection("gita_pages", metadata={"hnsw:space": "cosine"})

    if chunks:
        collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[{"page": chunk["page"]} for chunk in chunks]
        )

    print("Store: ChromaDB")
    print("Collection / index name: gita_pages")
    print("Vectors stored:", len(vectors))
    print("Distance metric: cosine")
    return model, collection
