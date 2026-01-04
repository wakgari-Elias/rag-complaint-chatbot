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
- **Task 3–4**: Use pre-built embeddings and vector store to develop the full RAG chatbot and UI  

**Branch for Task 1**: `task-1`  


