import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import tempfile
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="Research RAG Chatbot", page_icon="📄", layout="centered")
st.title("📄 Research RAG Chatbot")
st.caption("Upload a research paper and chat with it")

# ── Sidebar: API key + model settings ────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenRouter API Key", type="password", placeholder="sk-or-v1-...")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Enter your API key")
    st.markdown("2. Upload a PDF")
    st.markdown("3. Ask questions!")
    st.markdown("---")
    if st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()

# ── Session state init ────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ── PDF Upload ────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload your research paper (PDF)", type="pdf")

@st.cache_resource(show_spinner="Building vector store...")
def build_chain(file_bytes: bytes, filename: str, api_key: str):
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    # Load + split
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # Embed + store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)

    # LLM
    model = ChatOpenAI(
        model="meta-llama/llama-3.1-70b-instruct",
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.7
    )

    # Condense prompt
    contextualize_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, rephrase the follow up question to be a standalone question, in its original language.")
    ])
    history_aware_retriever = create_history_aware_retriever(model, db.as_retriever(), contextualize_prompt)

    # QA prompt
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using the following context:\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])
    question_answer_chain = create_stuff_documents_chain(model, qa_prompt)
    qa = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    os.unlink(tmp_path)
    return qa

# ── Build chain when PDF uploaded ────────────────────────────
if uploaded_file and api_key:
    if st.session_state.pdf_name != uploaded_file.name:
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.session_state.pdf_name = uploaded_file.name

    st.session_state.qa_chain = build_chain(
        uploaded_file.read(), uploaded_file.name, api_key
    )
    st.success(f"✅ Ready! Chatting with **{uploaded_file.name}**")

elif uploaded_file and not api_key:
    st.warning("⚠️ Please enter your OpenRouter API key in the sidebar.")
elif not uploaded_file:
    st.info("👆 Upload a PDF to get started.")

# ── Chat UI ───────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask something about the paper...", disabled=st.session_state.qa_chain is None):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.qa_chain.invoke({
                "input": prompt,
                "chat_history": st.session_state.chat_history
            })
            answer = result["answer"]
        st.markdown(answer)

        # Show source chunks in expander
        if result.get("context"):
            with st.expander("📚 Source chunks used"):
                for i, doc in enumerate(result["context"], 1):
                    st.markdown(f"**Chunk {i}** (page {doc.metadata.get('page', '?')})")
                    st.caption(doc.page_content[:300] + "...")

    # Update history
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    st.session_state.chat_history.append(AIMessage(content=answer))
