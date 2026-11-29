"""
Streamlit app for Agentic RAG.
Phase 3: LangGraph agent that decides when to retrieve and can perform multi-step reasoning.
"""
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agentic_rag import (
    build_vectorstore,
    create_agent,
    load_vectorstore,
    run_agent,
)
from src.document_loader import load_documents

load_dotenv()

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")

st.title("🤖 Agentic RAG Document Q&A")
st.caption("Phase 3: LangGraph agent · Free API (Groq/Gemini) + local embeddings")

# Sidebar
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    process_btn = st.button("Process & Index Documents", type="primary")

    st.divider()
    st.header("Settings")
    persist_dir = st.text_input("Vector store path", value="./chroma_db_agentic")
    if st.button("Load existing index"):
        vs = load_vectorstore(persist_dir)
        if vs:
            st.session_state.vectorstore = vs
            st.session_state.agent = create_agent(vs)
            st.success("Index and agent loaded")
        else:
            st.warning("No existing index found")

    st.divider()
    st.caption("The agent decides when to retrieve and can call the tool multiple times.")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if process_btn and uploaded_files:
    with st.spinner("Loading and indexing documents..."):
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_paths = []
            for uf in uploaded_files:
                tmp_path = Path(tmpdir) / uf.name
                tmp_path.write_bytes(uf.getvalue())
                temp_paths.append(tmp_path)

            docs = load_documents(temp_paths)
            if not docs:
                st.error("No documents could be loaded.")
            else:
                st.session_state.vectorstore = build_vectorstore(docs, persist_dir)
                st.session_state.agent = create_agent(st.session_state.vectorstore)
                st.session_state.messages = []
                st.success(f"Indexed {len(docs)} document(s). Agent is ready!")

# Chat
st.subheader("Chat with the Agent")

for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant"):
            st.write(msg.content)
            if getattr(msg, "tool_calls", None):
                with st.expander("Tool calls"):
                    for tc in msg.tool_calls:
                        st.write(f"**{tc['name']}**")
                        st.json(tc.get("args", {}))
    elif isinstance(msg, ToolMessage):
        with st.chat_message("assistant"):
            with st.expander("Retrieved context"):
                st.text(msg.content[:2000] + ("..." if len(msg.content) > 2000 else ""))

if st.session_state.agent is None:
    st.info("Upload and process documents to start chatting with the agent.")
else:
    if prompt := st.chat_input("Ask a question about the documents..."):
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)

        with st.spinner("Agent is thinking..."):
            try:
                result = run_agent(
                    st.session_state.agent,
                    prompt,
                    history=st.session_state.messages[:-1],
                )
                # Update history with all new messages from this turn
                new_messages = result["messages"][len(st.session_state.messages) - 1 :]
                st.session_state.messages.extend(new_messages)

                # Display the final answer
                final = result["messages"][-1]
                with st.chat_message("assistant"):
                    if isinstance(final, AIMessage):
                        st.write(final.content)
                        if getattr(final, "tool_calls", None):
                            with st.expander("Tool calls this turn"):
                                for tc in final.tool_calls:
                                    st.write(f"**{tc['name']}**")
                                    st.json(tc.get("args", {}))
            except Exception as e:
                st.error(f"Error: {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Modern Agentic AI Project | Phase 3 Agentic RAG")