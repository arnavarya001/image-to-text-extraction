from rank_bm25 import BM25Okapi

def build_bm25(chunks):
    words = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(words)

def retrieve(question, chunks, model, collection, bm25=None, top_k=3, hybrid=True):
    query_vector = model.encode([question]).tolist()[0]
    dense_result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k if not hybrid else max(top_k, 5), len(chunks))
    )

    dense_ids = dense_result["ids"][0]
    dense_docs = dense_result["documents"][0]
    dense_meta = dense_result["metadatas"][0]

    if not hybrid:
        return [
            {"id": dense_ids[i], "text": dense_docs[i], "page": dense_meta[i]["page"], "score": 1/(i+1)}
            for i in range(min(top_k, len(dense_ids)))
        ]

    if bm25 is None:
        bm25 = build_bm25(chunks)

    scores = bm25.get_scores(question.lower().split())
    bm25_order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]

    # Reciprocal Rank Fusion combines the dense and keyword rankings.
    fused = {}
    for rank, chunk_id in enumerate(dense_ids, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)

    for rank, index in enumerate(bm25_order, start=1):
        chunk_id = chunks[index]["id"]
        fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)

    lookup = {chunk["id"]: chunk for chunk in chunks}
    ranked_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]

    return [
        {**lookup[chunk_id], "score": fused[chunk_id]}
        for chunk_id in ranked_ids
    ]

def answer_question(question, results, threshold=0.012):
    if not results or results[0]["score"] < threshold:
        return "I couldn't find this in the document.", True

    best = results[0]
    answer = best["text"] + f" [page {best['page']}]"
    return answer, False
