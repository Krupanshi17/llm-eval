# evaluate.py
# Simple evaluation script for checking:
# - Relevance
# - Hallucination
# - Latency
# - Cost

import json
from datetime import datetime

from eval_io import parse_inputs
from embed_utils import embed, cosine_similarity, split_sentences
from rag_pipeline import pick_relevant_chunks


def main(chat_path, ctx_path):
    # Load chat + context
    data, all_chunks = parse_inputs(chat_path, ctx_path)

    user_text = data["user_text"]
    answer = data["assistant_text"]

    # 1. Pick only relevant chunks for this question
    used_chunks = pick_relevant_chunks(user_text, all_chunks, threshold=0.70)

    # if no chunks match, we still continue evaluation
    # (assistant should ideally say "I don't know" in this case)

    # 2. Relevance
    user_vec = embed(user_text)
    ans_vec = embed(answer)
    relevance = cosine_similarity(user_vec, ans_vec)

    # 3. Hallucination check
    # Compare each sentence in answer to only the relevant chunks
    sents = split_sentences(answer)
    unsupported = []

    chunk_vecs = []
    for c in used_chunks:
        chunk_vecs.append((c["id"], embed(c["text"])))

    for s in sents:
        s_vec = embed(s)

        best_sim = 0.0
        best_id = None

        for cid, cvec in chunk_vecs:
            sim = cosine_similarity(s_vec, cvec)
            if sim > best_sim:
                best_sim = sim
                best_id = cid

        if best_sim < 0.75:
            unsupported.append({
                "sentence": s,
                "similarity": round(best_sim, 4),
                "closest_chunk": best_id
            })

    if sents:
        halluc_score = len(unsupported) / len(sents)
    else:
        halluc_score = 0.0

    # 4. Latency
    latency = None
    try:
        u = data["user_timestamp"].replace("Z", "+00:00")
        a = data["assistant_timestamp"].replace("Z", "+00:00")
        t1 = datetime.fromisoformat(u)
        t2 = datetime.fromisoformat(a)
        latency = int((t2 - t1).total_seconds() * 1000)
    except:
        latency = None

    # 5. Cost estimate
    approx_tokens = max(1, len(answer) // 4)
    cost = round((approx_tokens / 1_000_000) * 0.20, 8)

    # 6. Final output
    out = {
        "chat_id": data["chat_id"],
        "relevance_score": round(relevance, 4),
        "hallucination_score": round(halluc_score, 4),
        "unsupported_sentences": unsupported,
        "chunks_used": [c["id"] for c in used_chunks],
        "latency_ms": latency,
        "estimated_cost_usd": cost
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(
        "samples/sample-chat-conversation-01.json",
        "samples/sample_context_vectors-01.json"
    )
