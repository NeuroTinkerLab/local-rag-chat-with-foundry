
# 🧩 FILE FINALE: rag_foundry_parallel_cpu.py

# --- Import delle librerie necessarie ---
import os
import pickle
import argparse
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
from typing import List, Tuple

import faiss
import numpy as np
import pandas as pd
import requests
import torch
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============== CONFIGURAZIONE GLOBALE ====================
EMBED_MODEL = "intfloat/multilingual-e5-base"
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_ENABLE = True
CHUNK_SIZE = 400
MAX_TOKENS = 700
TEMPERATURE = 0.1
TOP_K = 20
TOP_CONTEXT = 3
HYBRID_ALPHA = 0.6
FOUNDRY_URL = "http://127.0.0.1:7317/v1/chat/completions"
FOUNDRY_MODEL_NAME = "Phi-3.5-mini-instruct-generic-cpu:1"
SCRIPT_DIR_CONFIG = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(SCRIPT_DIR_CONFIG, "index_data")
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "docs_vectordb.index")
CHUNKS_META_PATH = os.path.join(INDEX_DIR, "chunks_meta.pkl")
TFIDF_PATH = os.path.join(INDEX_DIR, "tfidf.pkl")
# ==========================================================

def estrai_testo(file_path: str) -> str:
    """Estrae il testo grezzo da vari formati di file."""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".pdf":
            reader = PdfReader(file_path)
            return " ".join([p.extract_text() or "" for p in reader.pages])
        elif ext == ".docx":
            doc = Document(file_path)
            return " ".join([p.text for p in doc.paragraphs])
        elif ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".xlsx":
            testo_completo = []
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                if not df.empty:
                    testo_completo.extend([str(cell) for cell in df.to_numpy().flatten()])
            return " ".join(testo_completo)
        else:
            return ""
    except Exception as e:
        logging.warning(f"Errore durante la lettura del file {file_path}: {e}")
        return ""

def estrai_chunks(args: Tuple[str, int]) -> List[Tuple[str, str]]:
    """Divide il testo di un file in chunk."""
    file_path, chunk_size = args
    testo = estrai_testo(file_path)
    if not testo:
        return []
    parole = testo.split()
    chunks = [" ".join(parole[i:i+chunk_size]) for i in range(0, len(parole), chunk_size)]
    return [(os.path.basename(file_path), c.strip()) for c in chunks if c.strip()]

def score_pair(pair, model_name, device):
    """Funzione ausiliaria per il reranking parallelo."""
    domanda, chunk_text = pair
    if not hasattr(score_pair, 'reranker'):
        score_pair.reranker = CrossEncoder(model_name, device=device, max_length=512)
    return score_pair.reranker.predict((domanda, chunk_text), show_progress_bar=False)

class RAGSystem:
    """Classe che incapsula tutta la logica del sistema RAG."""
    def __init__(self, cartella_documenti: str):
        self.cartella_docs = cartella_documenti
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"🚀 Sistema RAG avviato sul dispositivo: {self.device.upper()}")
        os.makedirs(INDEX_DIR, exist_ok=True)
        logging.info(f"📦 Dati di indice verranno salvati in: {INDEX_DIR}")
        logging.info(f"⏳ Caricamento del modello embedder '{EMBED_MODEL}'...")
        self.encoder = SentenceTransformer(EMBED_MODEL, device=self.device)
        self.reranker = None
        if RERANK_ENABLE:
            logging.info(f"⏳ Caricamento del modello reranker '{RERANK_MODEL}'...")
            try:
                self.reranker = CrossEncoder(RERANK_MODEL, device=self.device, max_length=512)
            except Exception as e:
                logging.warning(f"Impossibile caricare il reranker ({e}). La funzione è disabilitata.")
                self.reranker = None
        self._carica_risorse()

    def _carica_risorse(self):
        """Carica i file di indice o avvia l'indicizzazione."""
        if not all(os.path.exists(p) for p in [FAISS_INDEX_PATH, CHUNKS_META_PATH, TFIDF_PATH]):
            logging.warning("File di indice non trovati. Avvio indicizzazione completa.")
            self.indicizza_tutti_documenti()
        if not os.path.exists(FAISS_INDEX_PATH):
             logging.critical("Fallimento critico dell'indicizzazione. Impossibile avviare il sistema.")
             exit()
        logging.info("📚 Caricamento risorse indicizzate...")
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(CHUNKS_META_PATH, "rb") as f: self.chunks = pickle.load(f)
        with open(TFIDF_PATH, "rb") as f: self.vectorizer, self.tfidf_matrix = pickle.load(f)
        model_dim = self.encoder.get_sentence_embedding_dimension()
        if self.index.d != model_dim:
            logging.warning(f"Dimensione indice {self.index.d} != dimensione modello {model_dim}. Ricostruisco l'indice...")
            self.indicizza_tutti_documenti()
            self._carica_risorse()

    def indicizza_tutti_documenti(self):
        """Processa i documenti e crea gli indici."""
        logging.info(f"\n📚 Indicizzazione dei documenti in '{self.cartella_docs}'...")
        estensioni = (".pdf", ".docx", ".txt", ".xlsx")
        files = [os.path.join(self.cartella_docs, f) for f in os.listdir(self.cartella_docs) if f.lower().endswith(estensioni)]
        if not files:
            logging.error("Nessun file supportato trovato nella cartella.")
            return
        with Pool() as pool:
            results = pool.map(estrai_chunks, [(f, CHUNK_SIZE) for f in files])
        flat_chunks = [item for sublist in results for item in sublist]
        if not flat_chunks:
            logging.error("Nessun chunk di testo estratto dai documenti. L'indicizzazione non può continuare.")
            return
        texts_raw = [c[1] for c in flat_chunks]
        texts_dense = [f"passage: {t}" for t in texts_raw]
        logging.info(f"🔢 Generazione embedding con '{EMBED_MODEL}'...")
        embeddings = self.encoder.encode(texts_dense, batch_size=128, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings.astype(np.float32))
        faiss.write_index(index, FAISS_INDEX_PATH)
        logging.info("🌿 Calcolo matrice TF-IDF...")
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=100000)
        tfidf_matrix = vectorizer.fit_transform([t.lower() for t in texts_raw])
        with open(TFIDF_PATH, "wb") as f: pickle.dump((vectorizer, tfidf_matrix), f)
        with open(CHUNKS_META_PATH, "wb") as f: pickle.dump(flat_chunks, f)
        logging.info(f"✅ Indicizzati {len(flat_chunks)} chunk da {len(files)} documenti!\n")

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalizza punteggi nell'intervallo [0, 1]."""
        min_val, max_val = scores.min(), scores.max()
        if max_val > min_val: return (scores - min_val) / (max_val - min_val)
        return np.zeros_like(scores)

    def search(self, domanda: str) -> List[Tuple[str, str]]:
        """Esegue la ricerca ibrida e il reranking."""
        num_total_chunks = len(self.chunks)
        k = min(TOP_K, num_total_chunks)
        if k == 0: 
            return []

        q_dense = f"query: {domanda.lower()}"
        q_emb = self.encoder.encode([q_dense], normalize_embeddings=True).astype(np.float32)
        dense_sims, dense_idx = self.index.search(q_emb, k)
        dense_scores = {idx: sim for idx, sim in zip(dense_idx[0], dense_sims[0]) if idx != -1}
        if dense_scores:
            norm_dense_scores = self._normalize_scores(np.array(list(dense_scores.values())))
            dense_scores = {idx: score for idx, score in zip(dense_scores.keys(), norm_dense_scores)}

        q_sparse = self.vectorizer.transform([domanda.lower()])
        sparse_sims = cosine_similarity(q_sparse, self.tfidf_matrix)[0]
        top_sparse_idx = np.argpartition(sparse_sims, -k)[-k:]
        sparse_scores = {idx: sparse_sims[idx] for idx in top_sparse_idx}
        if sparse_scores:
            norm_sparse_scores = self._normalize_scores(np.array(list(sparse_scores.values())))
            sparse_scores = {idx: score for idx, score in zip(sparse_scores.keys(), norm_sparse_scores)}

        candidate_indices = set(dense_scores.keys()) | set(sparse_scores.keys())
        combined_scores = [(idx, HYBRID_ALPHA * dense_scores.get(idx, 0) + (1 - HYBRID_ALPHA) * sparse_scores.get(idx, 0)) for idx in candidate_indices]
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        top_k_indices = [idx for idx, _ in combined_scores[:k]]
        retrieved_for_rerank = [self.chunks[i] for i in top_k_indices]

        if self.reranker and retrieved_for_rerank:
            logging.info(f"🔄 Esecuzione reranking parallelo su {len(retrieved_for_rerank)} candidati usando {cpu_count()} core...")
            pairs = [(domanda, chunk[1]) for chunk in retrieved_for_rerank]
            with Pool(processes=cpu_count()) as pool:
                scorer = partial(score_pair, model_name=RERANK_MODEL, device=self.device)
                scores = pool.map(scorer, pairs)
            scored_chunks = list(zip(retrieved_for_rerank, scores))
            scored_chunks.sort(key=lambda x: x[1], reverse=True)
            retrieved_final = [chunk for chunk, score in scored_chunks]
        else:
            retrieved_final = retrieved_for_rerank

        return retrieved_final[:TOP_CONTEXT]

    def start_chat(self, foundry_url: str = FOUNDRY_URL, foundry_model: str = FOUNDRY_MODEL_NAME):
        """Avvia il ciclo di chat interattiva."""
        print("\n💬 Chat RAG (Foundry Locale) — digita 'exit' per uscire")
        print("-" * 70)
        while True:
            domanda = input("\n❓ Domanda: ").strip()
            if not domanda or domanda.lower() == "exit":
                print("\n👋 Fine sessione.")
                break
            logging.info("🔍 Recupero contenuti più rilevanti...")
            retrieved = self.search(domanda)
            context = "\n\n---\n".join([f"[Da: {doc}]\n{text}" for doc, text in retrieved])
            prompt = f"Usa SOLO le informazioni seguenti per rispondere (non inventare nulla):\n{context}\n\nDomanda: {domanda}\n\nRegole:\n1. Se la risposta non è nel testo, scrivi: \"Non trovo la risposta nei documenti forniti.\"\n2. Non aggiungere nulla che non sia nei documenti.\n3. Cita sempre la fonte [Da: nome_file].\n4. Rispondi in italiano, in modo chiaro e conciso.\n\nRisposta:"
            payload = {"model": foundry_model, "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE}
            try:
                r = requests.post(foundry_url, json=payload, timeout=300)
                r.raise_for_status()
                risposta = r.json()["choices"][0]["message"]["content"].strip()
            except requests.exceptions.HTTPError as http_err:
                 logging.error(f"Errore HTTP {http_err.response.status_code}: {http_err.response.text[:200]}")
                 risposta = f"⚠️ Errore di comunicazione con il server del modello. Controlla i log."
                 continue
            except Exception as e:
                risposta = f"⚠️ Si è verificato un errore imprevisto. Controlla i log per i dettagli."
                logging.error(f"Errore nella chiamata al modello: {e}", exc_info=True)
            print("\n--- RISPOSTA ---")
            print(risposta)
            print("-" * 70)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description="Avvia una chat RAG con documenti locali.", formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--docs", type=str, default=None, help="Percorso alla cartella dei documenti.\nSe non specificato, cerca una cartella 'documenti' accanto alla cartella 'script'.")
    args = parser.parse_args()

    if args.docs:
        CARTELLA_DOCS = args.docs
        logging.info(f"Utilizzo il percorso documenti fornito dall'utente: {CARTELLA_DOCS}")
    else:
        logging.info("Nessun percorso fornito, utilizzo la modalità con percorso relativo.")
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
        CARTELLA_DOCS = os.path.join(PROJECT_ROOT, "documenti")

    logging.info(f"📂 Cartella dei documenti impostata su: {CARTELLA_DOCS}")
    if not os.path.isdir(CARTELLA_DOCS):
        logging.critical(f"La cartella dei documenti non esiste al percorso: {CARTELLA_DOCS}")
        logging.critical("Assicurati che il percorso sia corretto o che la struttura 'documenti/' e 'script/' sia presente.")
        exit()

    if os.path.exists(FAISS_INDEX_PATH):
        try:
            logging.info("ℹ️ Rimuovo vecchi file di indice per forzare una nuova indicizzazione...")
            os.remove(FAISS_INDEX_PATH)
            os.remove(CHUNKS_META_PATH)
            os.remove(TFIDF_PATH)
        except OSError as e:
            logging.warning(f"Errore durante la pulizia dei file di indice: {e}")
            
    rag_system = RAGSystem(cartella_documenti=CARTELLA_DOCS)
    rag_system.start_chat()