"""
Agentic RAG pipeline using LangGraph.
Agent can decide to retrieve documents (possibly multiple times) before answering.
"""
import os
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


def get_embeddings():
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")

    if provider == "groq":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=0.1,
        )
    elif provider == "gemini":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("GOOGLE_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.1,
        )
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def build_vectorstore(docs: List[Document], persist_directory: str = "./chroma_db") -> Chroma:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )


def load_vectorstore(persist_directory: str = "./chroma_db") -> Chroma | None:
    if not os.path.exists(persist_directory):
        return None
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def create_agent(vectorstore: Chroma):
    """Create a LangGraph agent with a retrieval tool."""
    llm = get_llm()

    @tool
    def retrieve_documents(query: str) -> str:
        """Search the document knowledge base for information relevant to the query.
        Use this tool when you need facts, details, or context from the uploaded documents.
        Returns the most relevant document chunks with their sources.
        """
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found."
        formatted = []
        for d in docs:
            source = d.metadata.get("source", "unknown")
            formatted.append(f"[Source: {source}]\n{d.page_content}")
        return "\n\n---\n\n".join(formatted)

    tools = [retrieve_documents]
    llm_with_tools = llm.bind_tools(tools)

    system_prompt = SystemMessage(
    content="""You are a document Q&A assistant. You have access to a knowledge base of uploaded documents via the retrieve_documents tool.

Rules:
1. For ANY question about the content of documents, ALWAYS call the retrieve_documents tool first.
2. Do not ask the user for the document name or content — the tool already searches everything that was uploaded.
3. You may call the tool multiple times with different queries if needed.
4. After retrieving, answer based only on the retrieved information and cite the sources.
5. Only skip the tool for pure greetings or questions that clearly have nothing to do with documents.
"""
)

    def agent_node(state: AgentState):
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_agent(agent, question: str, history: List[BaseMessage] | None = None) -> dict:
    """Invoke the agent and return the final answer plus intermediate messages."""
    messages = list(history or [])
    messages.append(HumanMessage(content=question))
    result = agent.invoke({"messages": messages})
    return result