import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ===== Base Data =====
datasets = {
    "ticketing": [
        {"content": "Handles user requests like password resets, hardware issues, VPN, and software requests."}
    ],
    "user_management": [
        {"content": "Stores employee accounts and roles. Admins can assign and revoke access."}
    ],
    "notifications": [
        {"content": "Sends emails, Slack alerts, and system updates to users about ticket changes."}
    ]
}

# ===== Embedding Model =====
model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")

# ===== Build FAISS Index per MCP =====
mcp_indexes = {}
mcp_texts = {}

for mcp_name, data in datasets.items():
    texts = [item["content"] for item in data]
    embeddings = model.encode(texts, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # use Inner Product for cosine similarity
    index.add(embeddings)
    
    mcp_indexes[mcp_name] = index
    mcp_texts[mcp_name] = texts

# ===== Fetch Function =====
def fetch_from_mcp(mcp_name, query, k=1):
    print(f"\n[LOG] Executing MCP='{mcp_name}' for query: '{query}'")
    index = mcp_indexes[mcp_name]
    texts = mcp_texts[mcp_name]
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, k)
    results = [texts[i] for i in idxs[0]]
    print(f"[LOG] Vector Search result: {results} (scores={scores[0]})")
    return results

# ===== MCP Metadata =====
mcps = {
    "ticketing": {
        "description": "Handles IT tickets and technical support issues.",
        "handler": lambda query: fetch_from_mcp("ticketing", query)
    },
    "user_management": {
        "description": "Manages employee accounts, roles, and access control.",
        "handler": lambda query: fetch_from_mcp("user_management", query)
    },
    "notifications": {
        "description": "Sends alerts, email notifications, and Slack updates.",
        "handler": lambda query: fetch_from_mcp("notifications", query)
    }
}

# ===== MCP Selection =====
mcp_names = list(mcps.keys())
mcp_descs = [mcps[name]["description"] for name in mcp_names]
mcp_embeddings = model.encode(mcp_descs, convert_to_numpy=True)
faiss.normalize_L2(mcp_embeddings)

def select_mcp(query: str):
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    similarities = cosine_similarity(q_emb, mcp_embeddings)[0]
    best_idx = np.argmax(similarities)
    best_mcp = mcp_names[best_idx]
    print(f"[LOG] Selected MCP: {best_mcp} (score={similarities[best_idx]:.3f})")
    return mcps[best_mcp]["handler"]

# ===== Test Queries =====
queries = [
    "How are users notified about ticket updates?",
    "Where are employee roles stored?",
    "How can I request help for software issues?"
]

for q in queries:
    handler = select_mcp(q)
    results = handler(q)
