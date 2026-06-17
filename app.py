# app.py
from dotenv import load_dotenv
# Initialize environment configurations before importing any local modules
load_dotenv()

import os
import streamlit as st
import chromadb
from pypdf import PdfReader
from core_logic import execute_rag_pipeline

# Page Setup
st.set_page_config(
    page_title="Multi-Tab Automated RAG Engine",
    page_icon="🤖",
    layout="centered"
)

# Global API Key Guardrail Check
if not os.environ.get("GROQ_API_KEY"):
    st.error("⚠️ Environment error: 'GROQ_API_KEY' is not set in your .env file.")

# Persistent Vector DB Initialization Caching
@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path="./chroma_db")

chroma_client = get_chroma_client()

# Initialize session-specific state variables to keep tabs completely isolated
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_collection_name" not in st.session_state:
    st.session_state.current_collection_name = None

# --- SIDEBAR: DYNAMIC PDF INGESTION PANEL ---
with st.sidebar:
    st.header("📁 Document Ingestion")
    st.write("Upload a document for this specific tab session.")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")
    
    if uploaded_file is not None:
        # Create a unique alphanumeric collection name bound to this file string
        safe_collection_name = "".join(c for c in uploaded_file.name if c.isalnum()).lower()[:60]
        
        # If switching files in this tab, reset the chat history for accuracy
        if st.session_state.current_collection_name != safe_collection_name:
            st.session_state.chat_history = []
            st.session_state.current_collection_name = safe_collection_name
        
        # Fetch or create the specific collection
        collection = chroma_client.get_or_create_collection(name=safe_collection_name)
        
        # Ingest only if the collection database layer is completely empty
        if collection.count() == 0:
            with st.spinner("Processing new document structure..."):
                try:
                    reader = PdfReader(uploaded_file)
                    documents = []
                    metadatas = []
                    ids = []
                    
                    chunk_size = 1200
                    overlap = 200
                    full_text = ""
                    
                    for page_num, page in enumerate(reader.pages):
                        page_text = page.extract_text()
                        if page_text:
                            full_text += f"\n--- Page {page_num + 1} ---\n" + page_text
                    
                    start = 0
                    idx = 0
                    while start < len(full_text):
                        end = start + chunk_size
                        chunk = full_text[start:end]
                        
                        documents.append(chunk)
                        metadatas.append({"source": uploaded_file.name, "chunk_index": idx})
                        ids.append(f"chunk_{idx}")
                        
                        idx += 1
                        start += (chunk_size - overlap)
                    
                    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
                    st.sidebar.success("✅ Vectors successfully mapped!")
                except Exception as e:
                    st.sidebar.error(f"Ingestion processing failed: {str(e)}")
        else:
            st.sidebar.info("📖 Vector layers successfully recovered from storage.")
    else:
        # If file is cleared, wipe session states
        st.session_state.current_collection_name = None
        st.session_state.chat_history = []

# --- MAIN UI CONTAINER ---
if st.session_state.current_collection_name is not None and uploaded_file is not None:
    st.title(f"💬 Active Session: {uploaded_file.name}")
    st.subheader("Isolated multi-tab sandbox active. Ask anything below.")

    # Fetch the collection inside the main container explicitly using session state mapping
    active_collection = chroma_client.get_collection(name=st.session_state.current_collection_name)

    # Print out persistent conversation thread items
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Wait for text input strings
    if user_input := st.chat_input("Type your question here...", key="chat_input_field"):
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.chat_message("assistant"):
            with st.spinner("Scanning isolated vector spaces..."):
                # Execute pipeline passing the session-locked database reference
                reply = execute_rag_pipeline(user_query=user_input, collection=active_collection)
                st.markdown(reply)
                
        st.session_state.chat_history.append({"role": "assistant", "content": reply})

else:
    st.title("🤖 Isolated Multi-Tab RAG Engine")
    st.info("👋 Welcome! Drop a unique document into this tab's sidebar zone to spin up an isolated conversation playground.")