from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from datetime import datetime
from langchain.tools import tool
from langchain.chat_models import init_chat_model


from db.vector_db import init_chroma_client, get_or_create_collection



SYSTEM_PROMPT = """You are a helpful AI assistant that helps people find information.
You have access to the following tools:"""


def get_agent(model_name: str, temperature: float = 0):
    load_dotenv()

    model = ChatOllama(model=model_name, temperature=temperature)
    #model = init_chat_model("google_genai:gemini-2.5-flash")

    @tool
    def current_time() -> str:
        """Get the current time."""
        return f"Current time is: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

    @tool
    def get_study_material(query: str) -> str:
        """Retrieve study material from the vector database based on the query.
        Args:
            query: The search query string.
        Returns:
            A string containing the relevant study material.
        """
        client = init_chroma_client(persist_directory="./chroma_db")
        collection = get_or_create_collection(client, "study_materials", "Collection of study materials")
        results = collection.query(query_texts=[query], n_results=3)
        
        # Check if results exist and are not empty
        if results['ids'] and len(results['ids'][0]) > 0:
            # Combine multiple results for better context
            documents = results['documents'][0]
            combined_docs = "\n\n".join(documents[:3])  # Join top 3 results
            return f"Found study material:\n{combined_docs}"
        else:
            return f"No study material found for query: '{query}'. The database may be empty."

    tools = [current_time, get_study_material]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent