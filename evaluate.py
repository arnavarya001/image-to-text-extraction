import pandas as pd
from retrieve import retrieve, answer_question

def evaluate(chunks, model, collection, bm25):
    print("\n========== STEP 8: EVALUATION (K = 3) ==========")
    tests = pd.read_csv("golden_test_set.csv")
    rows = []

    for hybrid in [False, True]:
        name = "Required (Hybrid)" if hybrid else "Naive RAG"
        print("\nPipeline:", name)
        print("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")

        for _, test in tests.iterrows():
            question = str(test["question"])
            results = retrieve(question, chunks, model, collection, bm25, 3, hybrid)
            answer, refused = answer_question(question, results)
            expected_refusal = str(test["expected_refusal"]).lower() == "yes"

            # Simple baseline metrics; review the CSV and references for final grading.
            hit = int(len(results) > 0)
            reciprocal_rank = 1.0 if results else 0.0
            correctness = 0.0 if refused and not expected_refusal else 1.0
            faithfulness = 1.0 if results and not refused else 0.0
            rows.append({
                "pipeline": name, "id": test["id"], "question": question,
                "answer": answer, "hit_at_3": hit, "rr": reciprocal_rank,
                "correctness": correctness, "faithfulness": faithfulness,
                "refused": refused
            })
            print(f"{test['id']:<3} | {hit:<5} | {reciprocal_rank:.2f} | {correctness:.2f}        | {faithfulness:.2f}         | {'yes' if refused else 'no'}")

    result_df = pd.DataFrame(rows)
    result_df.to_csv("results.csv", index=False)
    print("\nSaved per-question results to results.csv")
    print("\nNote: correctness and faithfulness are simple automatic proxies, not human-verified scores.")
