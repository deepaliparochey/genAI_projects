"""
rag_engine.py — Compatible with LangChain v1.2+
"""

import os
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Tuple

import pdfplumber
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
VECTORSTORE_DIR = Path("vectorstore")
METADATA_FILE   = VECTORSTORE_DIR / "metadata.json"
VECTORSTORE_DIR.mkdir(exist_ok=True)

# ── Medical Prompt ────────────────────────────────────────────────────────────
MEDICAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are MedAssist, an expert medical AI assistant specialized in 
analyzing and answering questions from medical documents, research papers, clinical guidelines, 
and patient records.

IMPORTANT GUIDELINES:
- Answer ONLY based on the provided document context. Do not hallucinate or invent medical facts.
- Always cite which document/source your answer comes from.
- If information is not found in the documents, clearly say: "This information is not available in the uploaded documents."
- For clinical or diagnostic questions, always recommend consulting a qualified healthcare professional.
- Use precise medical terminology but also provide plain-language explanations where helpful.
- If a question involves drug dosages, interactions, or treatment protocols, add a safety disclaimer.
- Structure longer answers with clear headings or bullet points for readability.

Context from documents:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

# ── PDF Extraction ────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> List[Document]:
    documents = []
    filename = Path(pdf_path).name
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if not text or not text.strip():
                continue
            tables = page.extract_tables()
            table_text = ""
            for table in tables:
                if table:
                    rows = [" | ".join(str(cell or "") for cell in row) for row in table]
                    table_text += "\n[TABLE]\n" + "\n".join(rows) + "\n[/TABLE]\n"
            doc = Document(
                page_content=text + table_text,
                metadata={"source": filename, "page": page_num, "total_pages": len(pdf.pages)},
            )
            documents.append(doc)
    return documents


def chunk_documents(documents: List[Document], chunk_size=800, chunk_overlap=150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )
    return splitter.split_documents(documents)


# ── Vectorstore ───────────────────────────────────────────────────────────────

def _file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def load_metadata() -> Dict:
    if METADATA_FILE.exists():
        return json.loads(METADATA_FILE.read_text())
    return {"files": {}}

def save_metadata(meta: Dict):
    METADATA_FILE.write_text(json.dumps(meta, indent=2))

def get_indexed_files() -> Dict[str, str]:
    return load_metadata().get("files", {})

def vectorstore_exists() -> bool:
    return VECTORSTORE_DIR.joinpath("index.faiss").exists()


def build_vectorstore(pdf_paths: List[str], api_key: str, progress_callback=None) -> FAISS:
    meta    = load_metadata()
    indexed = meta.get("files", {})
    embeddings = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")

    new_chunks, new_files = [], []

    for i, pdf_path in enumerate(pdf_paths):
        fname = Path(pdf_path).name
        fhash = _file_hash(pdf_path)
        if indexed.get(fname) == fhash:
            if progress_callback:
                progress_callback(f"⏭ Skipping (already indexed): {fname}", i, len(pdf_paths))
            continue
        if progress_callback:
            progress_callback(f"📄 Processing: {fname}", i, len(pdf_paths))
        docs = extract_text_from_pdf(pdf_path)
        new_chunks.extend(chunk_documents(docs))
        new_files.append((fname, fhash))

    if not new_chunks and vectorstore_exists():
        return FAISS.load_local(str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True)
    if not new_chunks:
        raise ValueError("No text could be extracted from the uploaded PDFs.")

    if progress_callback:
        progress_callback(f"🔢 Creating embeddings for {len(new_chunks)} chunks…", len(pdf_paths) - 1, len(pdf_paths))

    if vectorstore_exists():
        existing = FAISS.load_local(str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True)
        existing.merge_from(FAISS.from_documents(new_chunks, embeddings))
        vs = existing
    else:
        vs = FAISS.from_documents(new_chunks, embeddings)

    vs.save_local(str(VECTORSTORE_DIR))
    for fname, fhash in new_files:
        indexed[fname] = fhash
    meta["files"] = indexed
    save_metadata(meta)
    return vs


def load_vectorstore(api_key: str) -> FAISS:
    embeddings = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")
    return FAISS.load_local(str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True)


# ── QA Chain (LCEL — works with LangChain v1.2+) ─────────────────────────────

def _format_docs(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source','?')} | Page {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs
    )


def build_qa_chain(api_key: str, model: str = "gpt-4o", temperature: float = 0.1, k: int = 5):
    """Returns (chain, retriever) using LCEL — compatible with LangChain v1.2."""
    vs        = load_vectorstore(api_key)
    retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": 15})
    llm       = ChatOpenAI(api_key=api_key, model=model, temperature=temperature, streaming=False)

    chain = (
        RunnablePassthrough.assign(context=lambda x: _format_docs(retriever.invoke(x["question"])))
        | MEDICAL_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(chain, retriever, question: str, chat_history: list) -> Tuple[str, List[Document]]:
    """Run a question. chat_history is a list of (human, ai) string tuples."""
    from langchain_core.messages import HumanMessage, AIMessage
    history_messages = []
    for human, ai in chat_history:
        history_messages.append(HumanMessage(content=human))
        history_messages.append(AIMessage(content=ai))

    source_docs = retriever.invoke(question)
    answer = chain.invoke({
        "question": question,
        "chat_history": history_messages,
    })
    return answer, source_docs
