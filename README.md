# LLM Response Evaluation – Assignment

This project evaluates how well an LLM responds in a real conversation.  
It checks four simple things:

1. Relevance – whether the answer stays on topic  
2. Hallucination – whether the answer relies only on the provided context  
3. Latency – how long the model took to respond  
4. Cost Estimate – a light token-based cost calculation  

The aim was to build something simple, readable, and easy for any engineer to extend.

---

# 1. How I Approached This Assignment

My approach was to treat this like a real internal tooling task.  
I focused on:

• correctness over complexity  
• small, understandable modules  
• code that looks human-written  
• clear evaluation metrics  
• easy debugging and extension  

Instead of creating a heavy framework, I built four small files that work together cleanly.  
Each file has one responsibility, which keeps the whole system transparent and predictable.

---

# 2. Local Setup Instructions

Clone the repository:
```bash
git clone https://github.com/Krupanshi17/llm-eval.git
cd llm-eval
```

(Optional) Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the evaluator:
```bash
python evaluate.py
```

The script reads the example chat + context JSONs inside `samples/`.

---

# 3. Folder Structure

```
llm-eval/
│
├── evaluate.py        → main evaluation script
├── eval_io.py         → loads JSON + extracts chat + context
├── embed_utils.py     → embeddings, cosine similarity, sentence split
├── rag_pipeline.py    → picks relevant chunks + builds grounded prompts
│
└── samples/           → example chat and context JSON files
```

---

# 4. Architecture of the Evaluation Pipeline

The pipeline is simple and built from four small components:

### eval_io.py
• loads the chat file  
• extracts the last user message  
• extracts the last assistant message  
• reads context chunks  

### embed_utils.py
• converts text into embeddings  
• calculates cosine similarity  
• splits the assistant answer into sentences  

### rag_pipeline.py
• selects relevant chunks  
• builds a safe grounded prompt  

### evaluate.py
• calculates relevance score  
• detects hallucinations  
• lists unsupported sentences  
• identifies which chunk matched best  
• computes latency and a rough cost  
• prints a clean JSON summary  

---

# 5. Example Output

```json
{
  "chat_id": 78128,
  "relevance_score": 0.7908,
  "hallucination_score": 0.6667,
  "unsupported_sentences": [
    {
      "sentence": "Medications may cost around Rs 1,45,000 more",
      "similarity": 0.5018,
      "closest_chunk": 36724
    },
    {
      "sentence": "Embryo freezing and storage are additional",
      "similarity": 0.4437,
      "closest_chunk": 36724
    }
  ],
  "chunks_used": [36724],
  "latency_ms": 9000,
  "estimated_cost_usd": 1e-05
}
```

This output makes it easy to see:

• whether the answer stayed relevant  
• which lines were hallucinated  
• which chunk was closest  
• how fast the model responded  
• an approximate cost  

---

# 6. How Hallucination Detection Works

The evaluator checks hallucinations sentence by sentence:

1. Split the assistant reply into sentences.  
2. Embed each sentence.  
3. Compare every sentence with every context chunk.  
4. Pick the highest similarity score.  
5. If the score is below 0.75 → mark the sentence as unsupported.

This method identifies unsupported or invented claims without needing complicated rules.

---

# 7. Why I Designed the Solution This Way

I focused on simple, readable architecture rather than heavy abstractions.

• Every file has one responsibility  
• Easy for any engineer to understand in minutes  
• Easy to extend — metrics, embeddings, models  
• Cosine similarity is simple and explainable  
• No unnecessary dependencies or frameworks  

The project stays small but effective.  
It feels like a tool an engineer would actually maintain.

---

# 8. Scalability – Handling Millions of Evaluations Daily

Even though the assignment is small, the design supports large-scale execution.

• Embeddings are computed only when needed  
• The embedding model is lightweight and fast  
• No transformer or heavy model is loaded repeatedly  
• The evaluator is stateless → easy to parallelize  
• Works smoothly in batch jobs, microservices, or serverless functions  
• Sentence-level comparison reduces computation  
• Memory footprint stays minimal  

This keeps latency predictable and cost extremely low even at large volume.

---

# 9. Why This Evaluation Matters

LLMs often produce answers that *sound correct* but are not grounded in the context.  
This pipeline highlights such issues clearly through:

• listing unsupported sentences  
• showing similarity scores  
• showing which chunk matched  
• giving a clean JSON summary of relevance, hallucination, latency, and cost  


---

