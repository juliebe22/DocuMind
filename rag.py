
import os
import uuid
from pathlib import Path
from io import BytesIO

import chromadb
import fitz
import requests
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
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
BATCH_SIZE = 50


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

def extract_pdf_text(file_path: Path) -> str:
    """
    Tenta extrair o texto com PyMuPDF.
    Se não conseguir, utiliza pypdf como alternativa.
    """

    extracted_pages = []

    # Primeira tentativa: PyMuPDF
    try:
        with fitz.open(file_path) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                try:
                    page_text = page.get_text("text")

                    if page_text and page_text.strip():
                        extracted_pages.append(page_text)

                except Exception as error:
                    print(
                        f"Erro na página {page_number} "
                        f"com PyMuPDF: {error}"
                    )

    except Exception as error:
        print(f"Falha ao abrir PDF com PyMuPDF: {error}")

    text = "\n".join(extracted_pages).strip()

    if text:
        print(
            f"PyMuPDF extraiu aproximadamente "
            f"{len(text)} caracteres."
        )
        return text

    # Segunda tentativa: pypdf
    print("Tentando extrair o PDF com pypdf...")

    extracted_pages = []

    try:
        reader = PdfReader(
            str(file_path),
            strict=False
        )

        if reader.is_encrypted:
            raise ValueError(
                "O PDF está protegido por senha."
            )

        for page_number, page in enumerate(reader.pages, start=1):

            try:
                page_text = page.extract_text()

                if page_text and page_text.strip():
                    extracted_pages.append(page_text)

            except Exception as error:
                print(
                    f"Erro na página {page_number} "
                    f"com pypdf: {error}"
                )

    except Exception as error:
        raise ValueError(
            f"Não foi possível extrair o texto do PDF. "
            f"Detalhes: {error}"
        )

    text = "\n".join(extracted_pages).strip()

    if not text:
        raise ValueError(
            "Nenhum texto foi extraído do PDF. "
            "Verifique se ele possui texto selecionável "
            "ou se precisa de OCR."
        )

    print(
        f"pypdf extraiu aproximadamente "
        f"{len(text)} caracteres."
    )

    return text


def extract_text(file_path: Path) -> str:

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        return extract_pdf_text(file_path)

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

    if overlap >= chunk_size:
        raise ValueError(
            "O overlap precisa ser menor que o tamanho do chunk."
        )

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

    if not safe_name:
        raise ValueError("Nome de arquivo inválido.")

    if not file_bytes:
        raise ValueError("O arquivo está vazio.")

    destination = UPLOAD_DIR / safe_name

    destination.write_bytes(file_bytes)

    print(f"Iniciando extração de: {safe_name}")

    # Extrai o texto
    text = extract_text(destination)

    if not text.strip():
        raise ValueError(
            f"Nenhum texto foi extraído de {safe_name}."
        )

    print(f"Texto extraído: {len(text)} caracteres.")

    # Divide o texto
    chunks = split_text(text)

    if not chunks:
        raise ValueError(
            f"Nenhum chunk foi gerado para {safe_name}."
        )

    print(f"Total de chunks gerados: {len(chunks)}")

    # Gera embeddings em lotes
    embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        batch_embeddings = embedding_model.encode(
            batch,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        embeddings.extend(batch_embeddings)

        print(
            f"Embeddings gerados: "
            f"{min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)}"
        )

    # Prepara os identificadores e metadados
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

    # Remove a versão anterior somente depois
    # de concluir a extração e os embeddings.
    collection.delete(
        where={"source": safe_name}
    )

    # Insere no ChromaDB em lotes
    for start in range(0, len(chunks), BATCH_SIZE):

        end = start + BATCH_SIZE

        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end]
        )

        print(
            f"Chunks armazenados: "
            f"{min(end, len(chunks))}/{len(chunks)}"
        )

    print(
        f"Documento {safe_name} indexado com sucesso!"
    )

    return len(chunks)


# =====================================================
# 7. BUSCA SEMÂNTICA
# =====================================================

def retrieve(question, top_k=4):

    if collection.count() == 0:
        return []

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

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

    # Integração opcional com n8n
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

            pass

    return answer
