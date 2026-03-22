import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import unicodedata

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


load_dotenv()

st.set_page_config(page_title="RAG Book Assistant")

st.title("📚 RAG Book Assistant")
st.write("Upload a PDF and ask questions from the document")

uploaded_file = st.file_uploader("Upload a PDF book", type="pdf")


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SafeSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model_name = model_name
        self.client = SentenceTransformer(model_name, trust_remote_code=True)

    def _sanitize_text(self, text):
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="ignore")
        elif not isinstance(text, str):
            text = str(text)

        text = unicodedata.normalize("NFKC", text)
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
        text = text.replace("\x00", " ").replace("\n", " ").replace("\r", " ")
        text = "".join(char for char in text if ord(char) >= 32 or char == "\t")
        text = " ".join(text.split()).strip()
        return text or " "

    def _encode_batch(self, texts):
        return self.client.encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

    def embed_documents(self, texts):
        sanitized_texts = [self._sanitize_text(text) for text in texts]

        try:
            return self._encode_batch(sanitized_texts)
        except TypeError:
            fallback_embeddings = []
            for text in sanitized_texts:
                try:
                    fallback_embeddings.extend(self._encode_batch([text]))
                except TypeError:
                    fallback_embeddings.extend(self._encode_batch([" "]))
            return fallback_embeddings

    def embed_query(self, text):
        return self._encode_batch([self._sanitize_text(text)])[0]


@st.cache_resource
def get_embeddings():
    return SafeSentenceTransformerEmbeddings(EMBEDDING_MODEL_NAME)


def prepare_texts_and_metadatas(chunks):
    texts = []
    metadatas = []

    for chunk in chunks:
        text = chunk.page_content

        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="ignore")
        elif not isinstance(text, str):
            text = str(text)

        text = text.replace('\x00', '')
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t\r')
        text = text.strip()

        if not text or len(text) <= 5 or len(text) >= 10000:
            continue

        metadata = {}
        for key, value in chunk.metadata.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                metadata[key] = value
            else:
                metadata[key] = str(value)

        texts.append(text)
        metadatas.append(metadata)

    return texts, metadatas


if uploaded_file:

    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    st.success("PDF uploaded successfully!")

    if st.button("Create Vector Database"):

        with st.spinner("Processing document..."):

            loader = PyPDFLoader(file_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            texts, metadatas = prepare_texts_and_metadatas(chunks)

            if not texts:
                st.error("No valid text found in the PDF")
            else:
                embeddings = get_embeddings()

                vectorstore = Chroma.from_texts(
                    texts=texts,
                    metadatas=metadatas,
                    embedding=embeddings,
                    persist_directory="chroma_db"
                )

                vectorstore.persist()

        st.success("Vector database created!")



if os.path.exists("chroma_db"):

    embeddings = get_embeddings()

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":4,
            "fetch_k":10,
            "lambda_mult":0.5
        }
    )

    llm = ChatMistralAI(model="mistral-small-2506")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
            ),
            (
                "human",
                """Context:
{context}

Question:
{question}
"""
            )
        ]
    )

    st.divider()
    st.subheader("Ask Questions From the Book")

    query = st.text_input("Enter your question")

    if query:

        docs = retriever.invoke(query)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        response = llm.invoke(final_prompt)

        st.write("### AI Answer")
        st.write(response.content)
