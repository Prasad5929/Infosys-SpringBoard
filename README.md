# Infosys Springboard AI Knowledge Retrieval Platform

## Windows PowerShell setup
```powershell
cd D:\path\to\infosys_rag_platform
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Milestone mapping
- M1: PDF/DOCX/TXT/CSV upload, extraction, chunking, TF-IDF vector representation and cosine-similarity retrieval.
- M2: query classification, retrieval, grounded response generation and coordinated query pipeline.
- M3: clarification prompt for short/ambiguous queries, SQLite conversation history, browser speech recognition, speech synthesis and source transparency.
- M4: query analytics, low-confidence/unanswered query tracking, knowledge-gap list, three seeded knowledge domains, response timing and final demo interface.

The application seeds sample documents for Artificial Intelligence, Cybersecurity and Education on first run. Upload your own documents in at least three domains for your final evaluation.

## Important technical note
This self-contained baseline uses TF-IDF with cosine similarity, not a transformer embedding model. It is a lightweight local retrieval baseline. If your mentor requires Sentence Transformers specifically, add that model and evaluate it separately. The optional Gemini response path requires `google-genai` and `GEMINI_API_KEY`; without it, the app uses a local extractive answer method grounded in retrieved text.

Do not invent accuracy or performance results. Run a labelled test set, record actual outcomes and report measured metrics.
