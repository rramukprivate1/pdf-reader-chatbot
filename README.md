# Universal Document RAG Chat Engine

An automated, isolated multi-tab Retrieval-Augmented Generation (RAG) chat application built using **Streamlit**, **ChromaDB**, and the **Groq API** (powered by the Llama-3.3-70b model). This application allows users to upload any PDF document, automatically chunks and indexes the content into vector space, and offers a localized chat interface to ask questions about the document.

## 🚀 Features
- **Dynamic File Ingestion:** Processes and builds customized storage layers dynamically based on the uploaded file's name.
- **Isolated Multi-Tab Sandboxing:** Allows users to open multiple browser tabs with different files simultaneously without context cross-contamination.
- **Persistent Local Caching:** Automatically skips file extraction if a document has been previously processed.

---

## 🛠️ Installation & Setup

Follow these steps to clone, configure, and run the project locally on your system.

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_GITHUB_USERNAME/multilingual-doc-chatbot.git](https://github.com/YOUR_GITHUB_USERNAME/multilingual-doc-chatbot.git)
cd multilingual-doc-chatbot