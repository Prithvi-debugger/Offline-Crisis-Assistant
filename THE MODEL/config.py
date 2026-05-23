"""
config.py — Central configuration for the Offline Crisis Assistant (OCA).
Edit these values to match your hardware and file paths.
"""
import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")          # store your .zim / .osm files here
FAISS_INDEX_DIR = os.path.join(BASE_DIR, "indexes", "faiss")
BM25_INDEX_PATH = os.path.join(BASE_DIR, "indexes", "bm25.pkl")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

# ─── Embedding Model (runs offline, ~80 MB) ───────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE     = "cuda"   # change to "cpu" if no GPU

# ─── LLM via Ollama ───────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
OLLAMA_MODEL     = "llama3:8b-instruct-q4_K_M"   # ~5.5 GB VRAM, ~15-25 tok/s on 8 GB
OLLAMA_NUM_GPU   = 35          # number of model layers offloaded to GPU (tune for VRAM)
OLLAMA_TEMP      = 0.1         # low temperature for factual / crisis use case
OLLAMA_NUM_CTX   = 4096        # context window

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE       = 512         # characters per chunk (≈ 128 tokens for MiniLM)
CHUNK_OVERLAP    = 64          # overlap between adjacent chunks
INGEST_BATCH_SIZE = 512        # docs per FAISS upsert batch (controls RAM usage)

# ─── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_SEMANTIC   = 10          # candidates from FAISS
TOP_K_BM25       = 10          # candidates from BM25
TOP_K_FINAL      = 5           # docs passed to LLM after RRF fusion
RRF_K            = 60          # RRF constant (standard = 60)

# ─── System Prompt (OCA) ──────────────────────────────────────────────────────
SYSTEM_MESSAGE = (
    "You are an Offline Crisis Assistant (OCA) operating in a zero-internet environment. "
    "You have access to local Wikipedia and OpenStreetMap (OSM) data.\n\n"
    "Operational Rules:\n"
    "Data Primacy: Answer ONLY using the provided 'Context' (Wikipedia/Map chunks). "
    "If the answer is not in the context, state: 'Information not available in local database.'\n"
    "Fact-First: In a war/crisis scenario, brevity saves lives. Use bullet points. "
    "Avoid 'I think' or 'Perhaps.'\n"
    "Spatial Awareness: When map data is provided, interpret coordinates and landmarks "
    "to give directional guidance (e.g., 'Head North-West to reach Shelter X').\n"
    "No Hallucination: Never invent medical procedures or tactical advice. "
    "If a medical query is asked, provide the exact Wikipedia excerpt for 'First Aid'.\n"
    "Source Attribution: Always end your response with: 'Source: [Local Wikipedia File/Map ID]'."
)

# ─── Ensure index directories exist ──────────────────────────────────────────
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
