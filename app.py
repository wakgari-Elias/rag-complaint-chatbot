# app.py
import gradio as gr
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
import numpy as np

# ────────────────────────────────────────────────
# CONFIG & PATHS
# ────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_STORE_PATH = "vector_store/task2_sample.faiss"
METADATA_PATH = "vector_store/task2_sample_metadata.pkl"
LLM_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"   # or path to your local model

# ────────────────────────────────────────────────
# LOAD COMPONENTS (do this once at startup)
# ────────────────────────────────────────────────

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Loading FAISS index and metadata...")
index = faiss.read_index(VECTOR_STORE_PATH)
with open(METADATA_PATH, "rb") as f:
    data = pickle.load(f)
    texts = data['texts']
    chunks_df = data['chunks_df']   # should be list of dicts with complaint_id, product_category, etc.

print("Loading LLM...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    device_map="auto" if torch.cuda.is_available() else None
)
llm_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device_map="auto" if torch.cuda.is_available() else "cpu",
    max_new_tokens=600,
    temperature=0.7,
    do_sample=True,
    top_p=0.9
)

# ────────────────────────────────────────────────
# RAG FUNCTIONS
# ────────────────────────────────────────────────

def retrieve(query, k=5):
    """Retrieve top-k relevant chunks"""
    query_emb = embedder.encode([query], normalize_embeddings=True).astype('float32')
    distances, indices = index.search(query_emb, k)
    
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx == -1:
            continue
        chunk_text = texts[idx]
        meta = chunks_df[idx]
        results.append({
            "text": chunk_text,
            "score": float(dist),
            "complaint_id": meta.get("complaint_id", "N/A"),
            "product_category": meta.get("product_category", "N/A")
        })
    return results

def build_prompt(query, retrieved_chunks):
    context = "\n\n".join([
        f"Complaint excerpt (Category: {r['product_category']} | ID: {r['complaint_id']}):\n{r['text']}"
        for r in retrieved_chunks
    ])
    
    prompt = f"""You are a helpful analyst at CrediTrust Financial.
Answer the user's question based ONLY on the following customer complaint excerpts.
Be concise, factual, and professional. If the context does not contain enough information, say so.

Context:
{context}

Question: {query}

Answer:"""
    return prompt

def rag_generate(query):
    """Full RAG pipeline with streaming"""
    retrieved = retrieve(query, k=5)
    
    if not retrieved:
        yield "No relevant complaints found.", "No sources available."
        return
    
    prompt = build_prompt(query, retrieved)
    
    # Stream generation
    full_answer = ""
    for chunk in llm_pipe(prompt, streamer=True):  # Gradio handles streaming natively
        token = chunk['generated_text'][-1] if isinstance(chunk, dict) else chunk
        full_answer += token
        yield full_answer, format_sources(retrieved)
    
    # Final yield with complete answer + sources
    yield full_answer, format_sources(retrieved)

def format_sources(retrieved):
    """Pretty format retrieved chunks for display"""
    if not retrieved:
        return "No sources retrieved."
    
    lines = ["**Retrieved Sources** (top 5 most relevant):"]
    for i, r in enumerate(retrieved, 1):
        lines.append(f"**{i}.** Category: {r['product_category']} | Complaint ID: {r['complaint_id']} | Score: {r['score']:.3f}")
        lines.append(f"```{r['text'][:400]}{'...' if len(r['text']) > 400 else ''}```")
        lines.append("")
    return "\n".join(lines)

# ────────────────────────────────────────────────
# GRADIO INTERFACE
# ────────────────────────────────────────────────

def clear_chat():
    return "", "", ""

with gr.Blocks(title="CrediTrust Complaint Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# CrediTrust Complaint Analyzer")
    gr.Markdown("Ask questions about customer complaints. Answers are based on real CFPB data.")
    
    with gr.Row():
        query_input = gr.Textbox(
            label="Your question",
            placeholder="e.g. Why are customers unhappy with credit cards?",
            lines=2,
            autofocus=True
        )
    
    with gr.Row():
        ask_btn = gr.Button("Ask", variant="primary", scale=1)
        clear_btn = gr.Button("Clear", variant="secondary", scale=0)
    
    answer_output = gr.Markdown(label="Answer", value="Waiting for your question...")
    sources_output = gr.Markdown(label="Sources", value="")
    
    # Streaming + events
    ask_btn.click(
        fn=rag_generate,
        inputs=query_input,
        outputs=[answer_output, sources_output],
        _js="() => {return []}"  # helps with streaming in some browsers
    )
    
    clear_btn.click(
        fn=clear_chat,
        outputs=[query_input, answer_output, sources_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,           # set to True for public link (temporary)
        debug=True
    )