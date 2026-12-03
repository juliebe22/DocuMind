# DocuMind

**Assistente inteligente de documentos com RAG e banco de dados vetorial.**

O DocuMind é uma aplicação que permite enviar documentos PDF e TXT, realizar perguntas sobre seus conteúdos e obter respostas geradas por inteligência artificial com base nas informações encontradas.

## Demonstração

🎥 **Vídeo de apresentação:** [Acessar no Google Drive](https://drive.google.com/file/d/1u5MGL4vEecAe7Wa7Pc7Ia_bpu95tyaAP/view?usp=sharing)

## Tecnologias

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- Google Gemini API
- PyMuPDF

## Como funciona

O projeto utiliza a arquitetura **RAG (Retrieval-Augmented Generation)**:

1. O usuário envia um documento PDF ou TXT.
2. O texto é extraído e dividido em fragmentos (*chunks*).
3. O Sentence Transformers gera embeddings.
4. O ChromaDB armazena os vetores e seus respectivos conteúdos.
5. Quando o usuário faz uma pergunta, o banco recupera os trechos semanticamente relevantes.
6. O Google Gemini utiliza esses trechos como contexto para gerar uma resposta.

## Funcionalidades

- Upload de documentos PDF e TXT.
- Extração e processamento de texto.
- Geração e armazenamento de embeddings.
- Busca semântica no ChromaDB.
- Respostas contextualizadas com IA.
- Exibição dos trechos recuperados.
- Persistência dos dados indexados.

## Instalação e execução

**1. Clone o repositório:**

```bash
git clone URL_DO_REPOSITORIO
cd DocuMind
```

**2. Crie e ative o ambiente virtual:**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Instale as dependências:**

```bash
pip install -r requirements.txt
```

**4. Configure as variáveis de ambiente:**

Crie um arquivo `.env` com sua chave da API Gemini:

```env
GEMINI_API_KEY=sua_chave_api
GEMINI_MODEL=models/gemini-3.5-flash-lite
```

**5. Execute a aplicação:**

```bash
streamlit run app.py
```
