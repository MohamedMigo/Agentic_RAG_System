import os
import shutil
import math
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

PERSIST_DIR = "./vectorstore"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

def build_or_load_vectorstore(chunks=None):
    embeddings = get_embeddings()
    if chunks:
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
    else:
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
    return vectorstore

# ------------------------------------------------------------------
# AGENTIC ENGINE WITH LCEL TOOL BINDING
# ------------------------------------------------------------------
class AgenticRAGRunner:
    def __init__(self, groq_api_key: str, vectorstore):
        self.retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 15}
        )
        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1
        )

        # 1. Define Knowledge Base Search Tool Function
        def search_knowledge_base(query: str) -> str:
            docs = self.retriever.invoke(query)
            if not docs:
                return "No relevant documents found in the course knowledge base."
            
            formatted = []
            for doc in docs:
                src = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", None)
                page_str = f" (Page {page + 1})" if page is not None else ""
                formatted.append(f"Source: {src}{page_str}\nContent: {doc.page_content}")
            return "\n\n---\n\n".join(formatted)

        # 2. Define Python Calculator Tool Function
        def calculate_expression(expression: str) -> str:
            try:
                allowed_names = {"math": math, "abs": abs, "round": round, "min": min, "max": max}
                result = eval(expression, {"__builtins__": None}, allowed_names)
                return f"Calculation Result: {result}"
            except Exception as e:
                return f"Calculator error: {str(e)}"

        # Convert to LangChain Tool Objects
        self.tools_map = {
            "search_course_knowledge_base": search_knowledge_base,
            "python_calculator": calculate_expression
        }

        # Define Tools Schema for LLM Tool Calling
        @tool
        def search_course_knowledge_base(query: str) -> str:
            """Search the ingested course documents for academic concepts, syllabus details, or exam info."""
            return search_knowledge_base(query)

        @tool
        def python_calculator(expression: str) -> str:
            """Calculate math or numeric expressions (e.g., grade averages, percentages, formulas)."""
            return calculate_expression(expression)

        self.tools = [search_course_knowledge_base, python_calculator]
        self.llm_with_tools = self.llm.bind_tools(self.tools)

    def invoke(self, inputs: dict) -> dict:
        user_input = inputs.get("input", "")
        intermediate_steps = []

        system_prompt = (
            "You are an autonomous Agentic RAG assistant for course Q&A.\n"
            "You have access to tools to answer user questions:\n"
            "- `search_course_knowledge_base`: Retrieve course information, lecture notes, or syllabus details.\n"
            "- `python_calculator`: Execute numerical math operations or grade aggregations.\n\n"
            "Analyze the user prompt and call the appropriate tool when necessary. "
            "Always cite sources when provided by the search tool."
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        # Step 1: Initial LLM decision & tool call generation
        chain = prompt | self.llm_with_tools
        response = chain.invoke({"input": user_input})

        # Step 2: Check if tools were called
        if response.tool_calls:
            tool_outputs = []
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                # Execute tool
                if tool_name in self.tools_map:
                    if tool_name == "search_course_knowledge_base":
                        obs = self.tools_map[tool_name](tool_args.get("query", user_input))
                    else:
                        obs = self.tools_map[tool_name](tool_args.get("expression", ""))
                    
                    class DummyAction:
                        def __init__(self, t_name, t_input):
                            self.tool = t_name
                            self.tool_input = t_input

                    intermediate_steps.append((DummyAction(tool_name, tool_args), obs))
                    tool_outputs.append(f"Tool `{tool_name}` Output:\n{obs}")

            # Step 3: Synthesis step - Generate final answer based on tool output
            synthesis_prompt = ChatPromptTemplate.from_messages([
                ("system", "Answer the user question strictly based on the tool outputs below. Always cite source filenames and pages if available."),
                ("human", "User Question: {input}\n\nTool Results:\n{tool_results}")
            ])
            synthesis_chain = synthesis_prompt | self.llm
            final_output = synthesis_chain.invoke({
                "input": user_input,
                "tool_results": "\n\n".join(tool_outputs)
            }).content
        else:
            final_output = response.content

        return {
            "output": final_output,
            "intermediate_steps": intermediate_steps
        }

def create_agentic_rag(groq_api_key: str, vectorstore):
    return AgenticRAGRunner(groq_api_key, vectorstore)