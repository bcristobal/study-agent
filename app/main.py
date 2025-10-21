from agent.agent import get_agent
from datetime import datetime
from db.vector_db import init_chroma_client, get_or_create_collection, add_document_to_collection
from dotenv import load_dotenv
import json

def format_content(content):
    """Format message content, handling both strings and structured data."""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        # Extract text from structured content
        text_parts = []
        for item in content:
            if isinstance(item, dict) and 'text' in item:
                text_parts.append(item['text'])
            elif isinstance(item, dict) and 'type' in item and item['type'] == 'text':
                text_parts.append(item.get('text', ''))
        return '\n'.join(text_parts) if text_parts else str(content)
    return str(content)

def main():
    load_dotenv()
    """
    print("📚 Adding study material to the vector database...")
    
    client = init_chroma_client(persist_directory="./chroma_db")
    collection = get_or_create_collection(client, "study_materials", "Collection of study materials")
    
    # Add document and verify
    add_document_to_collection(collection, "./documents/09_10_25_Clase_Completa_Robotica.pdf")
    
    # Check if collection has content
    count = collection.count()
    if count > 0:
        print(f"✅ Study material added! Collection now has {count} chunks.\n")
    else:
        print("⚠️  Warning: Collection is empty. PDF may not have loaded correctly.\n")
        return
    """
    
    start = datetime.now()
    agent = get_agent("llama3.2:latest", 0)
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What is MoveP? Check the study material."}]}
    )
    end = datetime.now()

    # Clean formatted output
    print("\n" + "="*80)
    print(f"🤖 AGENT EXECUTION TRACE")
    print(f"⏱️  Total Time: {end - start}")
    print("="*80 + "\n")

    messages = response["messages"]

    for i, msg in enumerate(messages):
        msg_type = msg.__class__.__name__
        
        if msg_type == "HumanMessage":
            print(f"👤 USER:")
            print(f"   {format_content(msg.content)}\n")
        
        elif msg_type == "ToolMessage":
            print(f"🔧 TOOL RESPONSE ({msg.name}):")
            content = format_content(msg.content)
            # Indent multi-line content
            for line in content.split('\n'):
                print(f"   {line}")
            print()
        
        elif msg_type == "AIMessage":
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                print("⚙️  AI THINKING (Tool Calls):")
                for tc in msg.tool_calls:
                    args_str = json.dumps(tc['args'], indent=2)
                    print(f"   → Calling: {tc['name']}")
                    print(f"   → Arguments: {args_str}")
                print()
            
            if msg.content:
                print(f"💬 AI RESPONSE:")
                content = format_content(msg.content)
                # Indent multi-line content
                for line in content.split('\n'):
                    print(f"   {line}")
                print()

    print("="*80)

if __name__ == "__main__":
    main()
