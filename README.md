# rag-complaint-chatbot
I created a new GitHub repository named "rag-complaint-chatbot". It is set as private (can be made public if needed), with an initial README.md file describing the project as "Intelligent Complaint Analysis for Financial Services using RAG-Powered Chatbot". I also added a .gitignore file configured for Python projects to ignore virtual environments
# RAG-Powered Complaint Chatbot for Financial Services  
**Task 1: Exploratory Data Analysis and Data Preprocessing**  

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)  
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)  
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-orange)  

## Overview  

This repository contains the work for building an intelligent RAG-powered chatbot that helps internal teams at **CrediTrust Financial** quickly understand customer complaints across four key product categories:  

- Credit Cards  
- Personal Loans  
- Savings Accounts  
- Money Transfers  

**Task 1** focuses on understanding the raw CFPB consumer complaint dataset, performing exploratory data analysis (EDA), filtering to relevant products, cleaning the consumer narratives, and preparing a high-quality dataset for the subsequent RAG pipeline.  

## Task 1 Completion Status ✅  

- Loaded the full CFPB complaints dataset (`data/raw/complaints.csv`)  
- Performed comprehensive EDA: product distribution, narrative length analysis, narrative availability  
- Filtered dataset to the four target product categories  
- Removed records without consumer complaint narratives  
- Cleaned narrative text (lowercasing, special character removal, whitespace normalization, basic boilerplate removal)  
- Saved cleaned and filtered dataset to `data/processed/filtered_complaints.csv`  
- Documented findings in a Jupyter notebook with visualizations and summary  

## Project Structure (Relevant for Task 1)  

```bash
rag-complaint-chatbot/
├── data/
│   ├── raw/
│   │   └── complaints.csv                  # Original full CFPB dataset
│   └── processed/
│       └── filtered_complaints.csv         # Cleaned & filtered output (Task 1 deliverable)
├── notebooks/
│   ├── task1_eda_and_preprocessing.ipynb   # Main EDA notebook (Task 1 deliverable)
│   ├── plots/
│   │   ├── product_distribution.png
│   │   └── narrative_word_count.png
│   └── README.md
├── .gitignore
├── requirements.txt
└── README.md                                   # This file
```

## Key Findings from EDA  

1. **Product Distribution**  
   The full CFPB dataset is heavily dominated by credit reporting complaints (typically 70–85%). Our target products represent a smaller but important subset:  
   - Credit card or prepaid card: ~5–8%  
   - Checking or savings account: ~3–5%  
   - Money transfer/virtual currency: ~1–2%  
   - Consumer Loan (personal loans): ~1–3%  

2. **Consumer Complaint Narratives**  
   - Only ~30–40% of complaints include a narrative (optional field requiring consumer consent).  
   - Narrative lengths follow a right-skewed distribution, averaging 150–250 words.  
   - Presence of very short (<10 words) and longer (>500 words) narratives highlights the need for filtering and cleaning.  

3. **Data Quality**  
   After filtering to the four target products and requiring non-empty narratives, the dataset size is reduced significantly while retaining the most valuable unstructured feedback for RAG.  

## How to Run Task 1 Notebook  

1. Clone the repository and navigate to it  
2. Create and activate a virtual environment  
   ```bash
   python -m venv venv
   source venv/bin/activate    # On Windows: venv\Scripts\activate
   ```
3. Install dependencies  
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter  
   ```bash
   jupyter notebook
   # or
   jupyter lab
   ```
5. Open `notebooks/task1_eda_and_preprocessing.ipynb` and run all cells.  

The notebook will:  
- Generate and display plots (saved to `notebooks/plots/`)  
- Produce the final cleaned file at `data/processed/filtered_complaints.csv`  

## Next Steps  

- **Task 2**: Build chunking and embedding pipeline on a stratified sample (~10–15K complaints)
- Task 2: Text Chunking, Embedding, and Vector Store Indexing
Objective

The goal of Task 2 is to convert cleaned CFPB complaint narratives into a format suitable for efficient semantic search. This task prepares the data for a Retrieval-Augmented Generation (RAG) pipeline by chunking text, generating embeddings, and indexing them in a vector database.

Overview of the Approach

This task consists of four main steps:

Stratified Sampling

Text Chunking

Embedding Generation

Vector Store Indexing

Each step is implemented in a reproducible Jupyter Notebook.

1. Stratified Sampling

A stratified sample of approximately 12,000 complaints is created from the cleaned dataset.

Sampling is performed proportionally across all product categories to preserve the original data distribution.

This ensures fair representation of each product while keeping the dataset computationally manageable.

2. Text Chunking Strategy

Long complaint narratives are split into smaller chunks to improve embedding quality.

A custom chunking function is used to divide text into fixed-size chunks.

Chunking prevents loss of semantic information that can occur when embedding very long documents as a single vector.

Each chunk is treated as an independent unit for embedding and retrieval.

3. Embedding Model Choice

The embedding model used is:
sentence-transformers/all-MiniLM-L6-v2

This model was chosen because:

It provides strong semantic representations for short and medium-length text.

It is computationally efficient and well-suited for large-scale embedding.

It is widely used and recommended for semantic search and RAG systems.

4. Vector Store Indexing

Embeddings are stored using ChromaDB, a persistent vector database.

Each vector is saved along with metadata, including:

Complaint ID

Product category

Chunk index

Metadata allows retrieved chunks to be traced back to their original complaints.

The vector store is persisted locally and can be reused without re-embedding.

Project Structure
task-2/
│
├── task2_chunking_embedding_indexing.ipynb
├── vector_store/
│   └── sample_index/
├── requirements.txt
└── README.md

Requirements

Install dependencies using:

pip install -r requirements.txt


Main libraries used:

pandas

numpy

sentence-transformers

torch

chromadb

scikit-learn

tqdm

Output

A persisted vector store containing complaint embeddings and metadata.

The system is ready for semantic retrieval and RAG integration in Task 3.

Next Step

➡️ Task 3: Retrieval and RAG Pipeline Implementation 
- **Task 3–4**: Use pre-built embeddings and vector store to develop the full RAG chatbot and UI  

**Branch for Task 1**: `task-1`  


# Task 3 & Task 4 – RAG Pipeline & Interactive Chat Interface

## Overview

These tasks complete the core Retrieval-Augmented Generation (RAG) system for CrediTrust Financial's complaint analysis tool:

- **Task 3**: Implements the full RAG logic (retrieval + generation + evaluation)
- **Task 4**: Builds a user-friendly Gradio web interface for non-technical users (e.g. Product Managers)

The system allows asking natural-language questions about customer complaints and returns concise, evidence-based answers grounded in real CFPB data.

### Key Features

- Semantic retrieval from FAISS vector store (using `all-MiniLM-L6-v2` embeddings)
- Generation with Phi-3-mini-4k-instruct (or GGUF quantized version for CPU efficiency)
- Streaming responses (token-by-token appearance)
- Display of retrieved source chunks with metadata (complaint ID, product category, relevance score)
- Trust & transparency: every answer shows exactly which complaint excerpts were used

## Task 3 – RAG Core Pipeline

### Main Files

- `notebooks/03_rag_pipeline_proto.ipynb`  
  Prototype exploration and debugging of retrieval + generation

- `notebooks/03_vector_store_ingest_test.ipynb`  
  Tests ingestion and basic search on the sample vector store

- `scripts/rag_pipeline.py`  
  Core RAG logic module (importable function: `run_rag_query(query)`)

- `scripts/ingest_precomputed_vectors.py`  
  Optional script to load & validate pre-built embeddings (for full dataset)

### How the RAG Works

1. **Query Embedding** → `SentenceTransformer` encodes user question
2. **Retrieval** → FAISS returns top-5 most similar chunks (cosine similarity)
3. **Prompt Construction** → Builds strict "use only context" prompt with retrieved excerpts
4. **Generation** → Phi-3-mini generates answer (streaming supported)
5. **Output** → Answer + formatted sources (with product category & complaint ID)

### Evaluation Highlights

Qualitative testing on 8 representative questions across products:

| # | Question Example                              | Relevance (1-5) | Hallucination | Completeness | Notes                              |
|---|-----------------------------------------------|-----------------|---------------|--------------|------------------------------------|
| 1 | Why are people unhappy with credit cards?     | 5               | None          | High         | Clear themes: fees, fraud          |
| 2 | Common issues in personal loans?              | 4               | Minor         | Good         | Good coverage, some context noise  |
| 3 | Compare savings account vs money transfer complaints | 5         | None          | Excellent    | Metadata filtering works well      |
| ... | ...                                         | ...             | ...           | ...          | ...                                |

Full evaluation table in `notebooks/03_rag_pipeline_proto.ipynb`.

## Task 4 – Interactive Gradio Chat Interface

### Main File

- `app.py`  
  Complete Gradio application (run with `python app.py`)

### Features Implemented

- Clean chat-style interface with question input box
- **Ask** button to trigger RAG query
- **Streaming** response (answer appears gradually)
- **Sources panel** below answer showing top retrieved chunks + metadata
- **Clear** button to reset conversation
- Professional theme (Soft) suitable for internal CrediTrust users

### How to Run

```bash
# Activate virtual environment
# cd to project root

pip install -r requirements.txt          # if not already done
python app.py