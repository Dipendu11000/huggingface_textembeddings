import requests
import numpy as np
from PyPDF2 import PdfReader
import chromadb
from chromadb.config import Settings

# ---------- helpers ----------
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "
    return text

def chunk_text(text, max_tokens=256):
    words = text.split()
    chunk, cur = [], 0
    for w in words:
        cur += 1
        chunk.append(w)
        if cur >= max_tokens:
            yield " ".join(chunk)
            chunk, cur = [], 0
    if chunk:
        yield " ".join(chunk)

# ---------- 1. load & chunk ----------
pdf_path = r"D:\Synchrony Documents\local_embeddings_ollama\MARKETING-MANAGEMENT-(MM)-SYNOPSIS.pdf"
full_text = extract_text_from_pdf(pdf_path)
chunks = list(chunk_text(full_text, max_tokens=256))

# ---------- 2. chroma setup ----------
client = chromadb.PersistentClient(path="./chroma_db")
coll_name = "marketing_chunks"
if coll_name in {c.name for c in client.list_collections()}:
    client.delete_collection(coll_name)
coll = client.create_collection(name=coll_name, metadata={"hnsw:space": "cosine"})

# ---------- 3. embed & insert chunks ----------
for idx, c in enumerate(chunks):
    emb = requests.post("http://localhost:11434/api/embeddings",
                        json={"model": "znbang/bge:small-en-v1.5-f32", "prompt": c}).json()["embedding"]
    coll.add(embeddings=[emb], documents=[c], metadatas=[{"chunk_id": idx}], ids=[f"c{idx}"])

# ---------- 4. embed & store query ----------
query = "What are the core philosophies of marketing?"
q_emb = requests.post("http://localhost:11434/api/embeddings",
                      json={"model": "znbang/bge:small-en-v1.5-f32", "prompt": query}).json()["embedding"]
coll.add(embeddings=[q_emb], documents=[query], metadatas=[{"type": "query"}], ids=["q0"])

# ---------- 5. top result ----------
top = coll.query(query_embeddings=[q_emb], n_results=1)
print("Top chunk:", top["documents"][0][0])

# ---------- 6. inspect library ----------
data = coll.get(include=["embeddings", "documents", "metadatas"])
embs = np.array(data["embeddings"])
print("Shape of stored embeddings:", embs.shape)
print("First 3 rows (first 5 dims each):\n", embs[:3, :5])