
import os
import uuid
from pathlib import Path

import chromadb
import fitz
import requests
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# =====================================================
# 1. CONFIGURAÇÕES
# =====================================================

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "documentos"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


# =====================================================
# 2. CARREGAR MODELO DE EMBEDDINGS
# =====================================================

print("Carregando modelo de embeddings...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)


# =====================================================
# 3. CONECTAR AO CHROMADB
# =====================================================

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# =====================================================
# 4. EXTRAIR TEXTO DOS DOCUMENTOS
# =====================================================

def extract_text(file_path: Path) -> str:

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        pages = []

        with fitz.open(file_path) as pdf:

            for page in pdf:
                pages.append(page.get_text("text"))

        return "\n".join(pages)

    elif extension == ".txt":

        return file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    else:

        raise ValueError(
            "Formato não suportado. Envie PDF ou TXT."
        )


# =====================================================
# 5. DIVIDIR O TEXTO EM CHUNKS
# =====================================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


# =====================================================
# 6. INDEXAR DOCUMENTOS NO BANCO VETORIAL
# =====================================================

def index_document(file_name, file_bytes):

    safe_name = Path(file_name).name

    destination = UPLOAD_DIR / safe_name

    destination.write_bytes(file_bytes)

    text = extract_text(destination)

    chunks = split_text(text)

    if not chunks:

        raise ValueError(
            f"Nenhum texto foi extraído de {safe_name}. "
            "Verifique se o PDF possui texto selecionável."
        )

    # Gera embeddings para todos os chunks.
    embeddings = embedding_model.encode(
        chunks,
        normalize_embeddings=True
    ).tolist()

    # Remove a versão anterior do mesmo documento.
    collection.delete(
        where={"source": safe_name}
    )

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    metadatas = [
        {
            "source": safe_name,
            "chunk": index
        }
        for index in range(len(chunks))
    ]

    # Salva textos, vetores e metadados no ChromaDB.
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


# =====================================================
# 7. BUSCA SEMÂNTICA
# =====================================================

def retrieve(question, top_k=4):

    if collection.count() == 0:
        return []

    # Converte a pergunta em embedding.
    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    # Recupera os trechos mais próximos.
    result = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    matches = []

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        matches.append({
            "text": document,
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "distance": distance
        })

    return matches


# =====================================================
# 8. GERAR RESPOSTA COM RAG
# =====================================================

def generate_answer(question, matches):

    if not matches:

        return (
            "Não encontrei informações nos documentos "
            "indexados para responder à sua pergunta."
        )

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")

    if not api_key or not model_name:

        raise RuntimeError(
            "Configure GEMINI_API_KEY e GEMINI_MODEL "
            "no arquivo .env."
        )

    # Monta o contexto com os trechos recuperados.
    context = "\n\n".join(
        (
            f"[Fonte: {item['source']} | "
            f"Trecho: {item['chunk']}]\n"
            f"{item['text']}"
        )
        for item in matches
    )

    prompt = f"""
Você é um assistente especializado em consultar documentos.

Responda sempre em português, com clareza e objetividade.

Utilize somente as informações presentes no CONTEXTO.

Se a resposta não estiver no contexto, informe que
não encontrou essa informação nos documentos.

Não invente informações.

CONTEXTO:
{context}

PERGUNTA:
{question}

RESPOSTA:
"""

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    answer = response.text or (
        "Não foi possível gerar uma resposta."
    )

    # Integração opcional com n8n.
    webhook_url = os.getenv("N8N_WEBHOOK_URL")

    if webhook_url:

        try:

            requests.post(
                webhook_url,
                json={
                    "question": question,
                    "answer": answer,
                    "sources": [
                        item["source"]
                        for item in matches
                    ]
                },
                timeout=8
            )

        except requests.RequestException:

            # A aplicação continua funcionando
            # mesmo se o n8n estiver indisponível.
            pass

    return answer
