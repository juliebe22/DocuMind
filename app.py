
import streamlit as st

from rag import (
    index_document,
    retrieve,
    generate_answer,
    collection
)


# =====================================================
# 1. CONFIGURAÇÃO DA PÁGINA
# =====================================================

st.set_page_config(
    page_title="DocuMind | RAG",
    page_icon="📚",
    layout="wide"
)


# =====================================================
# 2. CABEÇALHO
# =====================================================

st.title("📚 DocuMind")

st.subheader(
    "Assistente Inteligente de Documentos"
)

st.write(
    "Envie seus documentos e faça perguntas "
    "utilizando inteligência artificial e busca semântica."
)


# =====================================================
# 3. BARRA LATERAL — UPLOAD
# =====================================================

with st.sidebar:

    st.header("Adicionar documentos")

    uploads = st.file_uploader(
        "Selecione arquivos PDF ou TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Indexar documentos",
        type="primary"
    ):

        if not uploads:

            st.warning(
                "Selecione pelo menos um documento."
            )

        else:

            total_chunks = 0

            for uploaded in uploads:

                try:

                    count = index_document(
                        uploaded.name,
                        uploaded.getvalue()
                    )

                    total_chunks += count

                    st.success(
                        f"{uploaded.name}: "
                        f"{count} trechos indexados."
                    )

                except Exception as error:

                    st.error(
                        f"Erro em {uploaded.name}: {error}"
                    )

            st.info(
                f"Total de novos trechos: {total_chunks}"
            )

    st.divider()

    st.metric(
        "Trechos armazenados",
        collection.count()
    )

    st.caption(
        "Os vetores são armazenados localmente "
        "no ChromaDB."
    )


# =====================================================
# 4. CHAT
# =====================================================

st.header("Converse com seus documentos")

if "messages" not in st.session_state:

    st.session_state.messages = []


# Exibe o histórico da conversa.
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Campo de pergunta.
question = st.chat_input(
    "Digite sua pergunta sobre os documentos..."
)


# =====================================================
# 5. PROCESSAMENTO DA PERGUNTA
# =====================================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Buscando informações nos documentos..."
        ):

            try:

                # Recupera os trechos relevantes.
                matches = retrieve(
                    question,
                    top_k=4
                )

                # Gera a resposta com RAG.
                answer = generate_answer(
                    question,
                    matches
                )

                st.markdown(answer)

                # Exibe as fontes recuperadas.
                if matches:

                    with st.expander(
                        "Consultar fontes recuperadas"
                    ):

                        for item in matches:

                            st.markdown(
                                f"**{item['source']} "
                                f"— Trecho {item['chunk']}**"
                            )

                            st.write(item["text"])

                            st.caption(
                                "Distância cosseno: "
                                f"{item['distance']:.4f}"
                            )

            except Exception as error:

                answer = f"Ocorreu um erro: {error}"

                st.error(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
