# rag_pipeline.py
# Very small helper for selecting context chunks and creating a grounded prompt.

from embed_utils import embed, cosine_similarity

def pick_relevant_chunks(query, chunks, threshold=0.75):
    """
    Look at every chunk and keep the ones that are similar enough
    to the user's question.
    """
    query_vec = embed(query)
    selected = []

    for chunk in chunks:
        text = chunk.get("text", "")
        chunk_vec = embed(text)
        score = cosine_similarity(query_vec, chunk_vec)

        # keep only good matches
        if score >= threshold:
            selected.append({
                "id": chunk.get("id"),
                "text": text,
                "similarity": round(score, 4)
            })

    return selected


def build_grounded_prompt(user_question, chunks):
    """
    Build a simple prompt that forces the LLM to answer ONLY from the context.
    No guessing, no hallucinating.
    """
    # instructions for the model
    instructions = (
        "You must answer using ONLY the information in the context below.\n"
        "Do NOT guess or invent things.\n"
        "If the context does not contain the answer, say:\n"
        "\"I don’t have this information in the provided data.\"\n\n"
    )

    # join chunk texts
    context_text = ""
    for ch in chunks:
        context_text += f"[Chunk {ch['id']}]\n"
        context_text += f"{ch['text']}\n\n"

    # final message
    prompt = (
        instructions +
        "User question:\n" +
        user_question + "\n\n" +
        "Context:\n" +
        context_text +
        "Answer:\n"
    )

    return prompt
