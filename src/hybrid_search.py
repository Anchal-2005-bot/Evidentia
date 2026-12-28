
def hybrid_search(semantic_results, keyword_results, top_k=5):

    rrf_scores = {}
    chunk_data = {}

    for result in semantic_results:
        chunk_id = result["index"]
        rank = result["rank"]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (60 + rank)
        )

        chunk_data[chunk_id] = {
            "index": chunk_id,
            "text": result["text"],
            "semantic_rank": rank,
            "semantic_distance": result["distance"],
            "keyword_rank": None,
            "keyword_score": 0
        }

    for result in keyword_results:
        if result["score"] <= 0:
            continue

        chunk_id = result["index"]
        rank = result["rank"]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (60 + rank)
        )

        if chunk_id not in chunk_data:
            chunk_data[chunk_id] = {
                "index": chunk_id,
                "text": result["text"],
                "semantic_rank": None,
                "semantic_distance": None,
                "keyword_rank": rank,
                "keyword_score": result["score"]
            }
        else:
            chunk_data[chunk_id]["keyword_rank"] = rank
            chunk_data[chunk_id]["keyword_score"] = result["score"]

    ranked_chunks = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    final_results = []

    max_rrf_score = 2 / 61

    for chunk_id, score in ranked_chunks[:top_k]:

        retrieval_strength = min(
            100,
            (score / max_rrf_score) * 100
        )

        result = chunk_data[chunk_id].copy()

        result["rrf_score"] = score
        result["retrieval_strength"] = round(
            retrieval_strength, 2
        )

        final_results.append(result)

    return final_results
