# 🏥 MedAssist — Medical RAG Bot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot for medical documents.
Upload multiple PDFs (research papers, clinical guidelines, drug references, patient handbooks) and ask questions in natural language.

---

## How It Works

```
Your PDFs
   │
   ▼
PDF Text Extraction (pdfplumber)
   │
   ▼
Text Chunking (800 tokens, 150 overlap)
   │
   ▼
OpenAI Embeddings (text-embedding-3-small)
   │
   ▼
FAISS Vector Store (saved locally)
   │
   ▼
User Question → Similarity Search → Top-K Chunks
   │
   ▼
GPT-4o + Medical Prompt → Answer with Citations
```

---

## Setup

### 1. Prerequisites

- Python 3.9 or higher
- OpenAI API key (get one at https://platform.openai.com)

### 2. Install

```bash
# Create a virtual environment (recommended)
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Key

**Option A** — Environment file (recommended):
```bash
# Copy the example file
copy .env.example .env        # Windows
cp .env.example .env          # Mac/Linux

# Edit .env and add your key:
OPENAI_API_KEY=sk-your-key-here
```

**Option B** — Enter it directly in the app sidebar (no file needed).

### 4. Run

```bash
streamlit run app.py
```

Opens automatically at **http://localhost:8501**

---

## Usage

1. **Enter API Key** in the sidebar (or set in `.env`)
2. **Upload PDFs** — click the upload area, select one or multiple medical PDFs
3. **Click "Index Documents"** — extracts text, creates embeddings, saves to FAISS
4. **Ask questions** in the chat box
5. **View sources** — expand the Sources section under each answer to see which document/page the answer came from

### Example Questions
- "What are the diagnostic criteria for Type 2 diabetes mentioned in the documents?"
- "Summarize the treatment protocol for hypertension described in the guidelines."
- "Are there any drug interactions mentioned between metformin and ibuprofen?"
- "What does the research say about the efficacy of the treatment?"
- "List all contraindications mentioned across all uploaded documents."

---

## Features

| Feature | Details |
|---------|---------|
| Multi-PDF support | Upload and index unlimited PDFs |
| Incremental indexing | Re-uploading the same file is skipped (MD5 check) |
| Table extraction | Medical tables extracted alongside text |
| Conversation memory | Remembers previous questions in the same session |
| Source citations | Every answer shows which document & page it came from |
| Model selection | GPT-4o, GPT-4o-mini, GPT-4-turbo, GPT-3.5-turbo |
| Persistent vectorstore | Index is saved to disk; survives app restarts |
| Medical system prompt | Tuned for accuracy, safety disclaimers, and citations |
| MMR retrieval | Maximal Marginal Relevance for diverse, non-redundant chunks |

---

## Project Structure

```
medical-rag/
├── app.py              ← Streamlit UI
├── rag_engine.py       ← RAG core (PDF parsing, embeddings, chain)
├── requirements.txt    ← Python dependencies
├── .env.example        ← API key template
├── .env                ← Your API key (DO NOT commit)
├── vectorstore/        ← FAISS index (auto-created)
│   ├── index.faiss
│   ├── index.pkl
│   └── metadata.json   ← Tracks which files are indexed
└── README.md
```

---

## Cost Estimate (OpenAI)

| Operation | Model | Approx. Cost |
|-----------|-------|-------------|
| Indexing 10-page PDF | text-embedding-3-small | ~$0.001 |
| Each question | GPT-4o | ~$0.01–0.05 |
| Each question | GPT-4o-mini | ~$0.001–0.005 |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `AuthenticationError` | Check your OpenAI API key is correct |
| `No text extracted` | PDF may be scanned/image-based; OCR support can be added |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Slow indexing | Normal for large PDFs; embeddings are created in batches |

---

## Security Notes

- Never commit `.env` or `vectorstore/` to git
- Add to `.gitignore`:
```
.env
vectorstore/
__pycache__/
*.pyc
```

---

⚠️ **Medical Disclaimer:** This tool is for informational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.
