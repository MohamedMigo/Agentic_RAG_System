# 🤖 Autonomous Agentic RAG System

An autonomous decision-making Retrieval-Augmented Generation (RAG) agent built with **Llama 3.3**, **LangChain**, **ChromaDB**, and **Streamlit**. Unlike standard static RAG pipelines, this system utilizes function/tool calling to dynamically plan steps, execute vector knowledge base searches, and perform Python calculations to answer complex, multi-step queries.

---

## 🌟 Key Features

* **Autonomous Tool Selection:** Employs Llama 3.3 tool calling to independently decide when to search the knowledge base or execute math calculations.
* **Custom Tool Set:**
  * `search_course_knowledge_base`: Retrieves vector-embedded course material with MMR (Maximal Marginal Relevance) diversity filtering.
  * `python_calculator`: Executes safe Python expressions for grade aggregations, percentages, and math formulas.
* **Transparent Step-by-Step Logging:** Interactive Streamlit UI displays the agent's internal thought process, tool invocations, inputs, and outputs in real time.
* **Strict Source Attribution:** Answers directly reference document names and page numbers extracted from the knowledge base.
* **Multi-Format Ingestion:** Supports PDF, DOCX, CSV, and TXT files.

---

## 🛠️ Tech Stack

* **Language:** Python 3.11+
* **Frontend/UI:** Streamlit
* **LLM Engine:** ChatGroq (`llama-3.3-70b-versatile`)
* **Vector Database:** ChromaDB
* **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
* **Framework:** LangChain (LCEL & Tool Calling)
* **Document Loaders:** PyPDF, python-docx, pandas

---

## 📂 Directory Structure

```text
Agentic_RAG_System/
├── data/                    # Storage directory for uploaded course documents
├── vectorstore/             # Persistent ChromaDB vector database directory
├── src/
│   ├── __init__.py
│   ├── loader.py            # Document loaders & character-level splitters
│   └── agentic_engine.py    # Agentic Runner with Tool Calling & Search/Calculator Tools
├── app.py                   # Streamlit web interface with Agent Tool Logger
├── requirements.txt         # Project dependencies
├── .gitignore               # Ignored files (venv, data, vectorstore)
└── README.md                # Project documentation