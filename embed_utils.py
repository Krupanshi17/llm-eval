# embed_utils.py
# Quick utilities for embeddings + similarity.


import math
from sentence_transformers import SentenceTransformer

# load model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(text):
    if not text:
        return []
    # return as plain list
    v = model.encode(text)
    return v.tolist()


def cosine_similarity(a, b):
    if not a or not b:
        return 0.0

    # dot product
    dot = 0.0
    for x, y in zip(a, b):
        dot += x * y

    # norms
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))

    if na == 0 or nb == 0:
        return 0.0

    return dot / (na * nb)


def split_sentences(text):
    text = text.replace("\n", " ")
    parts = text.split(".")
    sents = []
    for p in parts:
        p = p.strip()
        if p:
            sents.append(p)
    return sents
