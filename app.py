import os
import streamlit as st
from src.loader import load_all_documents, get_document_chunks
from src.agentic_engine import build_or_load_vectorstore, create_agentic_rag

st.set_page_config(page_title="Agentic RAG System", page_icon="🤖", layout="wide")

custom_css = """
<style>
    .main { background-color: #0d1117; }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #8B5CF6, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .hero-subtitle { color: #9CA3AF; font-size: 1.05rem; margin-bottom: 25px; }
    .agent-step {
        background-color: #161b22;
        border-left: 4px solid #8B5CF6;
        padding: 12px;
        margin-bottom: 10px;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #E5E7EB;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    groq_api_key = st.text_input("Groq API Key", type="password")
    
    st.divider()
    st.markdown("### 📁 Knowledge Base Upload")
    uploaded_files = st.file_uploader(
        "Upload Course Documents", 
        type=["pdf", "csv", "docx", "txt"], 
        accept_multiple_files=True
    )
    
    if st.button("Build Knowledge Base", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("⚠️ Please upload at least one document.")
        else:
            os.makedirs("./data", exist_ok=True)
            for file in uploaded_files:
                with open(os.path.join("./data", file.name), "wb") as f:
                    f.write(file.getbuffer())
            
            with st.spinner("⏳ Indexing documents into Vector Database..."):
                docs = load_all_documents("./data")
                chunks = get_document_chunks(docs)
                vectorstore = build_or_load_vectorstore(chunks)
                st.success(f"✅ Indexed {len(chunks)} chunks successfully!")

# Main Title
st.markdown('<div class="hero-title">🤖 Agentic RAG System</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Autonomous Decision-Making Agent with Tools for Vector Search & Calculations</div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_query = st.chat_input("Ask a complex question or calculation from course materials...")

if user_query:
    if not groq_api_key:
        st.error("⚠️ Please enter your Groq API Key in the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
            
        with st.chat_message("assistant"):
            with st.spinner("🤖 Agent is planning, selecting tools & executing..."):
                try:
                    vectorstore = build_or_load_vectorstore()
                    agent_executor = create_agentic_rag(groq_api_key, vectorstore)
                    
                    response = agent_executor.invoke({"input": user_query})
                    final_answer = response["output"]
                    intermediate_steps = response.get("intermediate_steps", [])
                    
                    st.markdown(final_answer)
                    
                    # Display Agent Tool Execution Steps
                    if intermediate_steps:
                        with st.expander("🛠️ View Agent Tool Calls & Planning Steps", expanded=True):
                            for action, observation in intermediate_steps:
                                st.markdown(f"""
                                <div class="agent-step">
                                    <b>🔧 Tool Called:</b> <code>{action.tool}</code><br>
                                    <b>📥 Tool Input:</b> <code>{action.tool_input}</code><br>
                                    <b>📤 Tool Output Summary:</b><br>
                                    <i>{str(observation)[:350]}...</i>
                                </div>
                                """, unsafe_allow_html=True)
                                
                    st.session_state.messages.append({"role": "assistant", "content": final_answer})
                except Exception as e:
                    st.error(f"❌ Error during agent execution: {str(e)}")