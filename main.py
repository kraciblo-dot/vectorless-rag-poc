from dotenv import load_dotenv
from src.pipeline import VectorlessRAG

def main():
    load_dotenv()
    
    try:
        rag = VectorlessRAG(data_path="vectorless-rag-poc\data\document.json")
    except Exception as e:
        print(f"Error initializing RAG: {e}")
        return
    
    print("==================================================")
    print("Vectorless RAG Chatbot Initialized")
    print("Type your question below. Type 'exit' or 'quit' to stop.")
    print("==================================================\n")
    
    # Interactive Chat Loop
    while True:
        user_query = input("You: ")
        
        # Check if the user wants to exit
        if user_query.lower() in ['exit', 'quit']:
            print("Bot: Goodbye!")
            break
        
        if not user_query.strip():
            continue
            
        # Process the query through the RAG pipeline
        try:
            rag.ask(user_query)
        except Exception as e:
            print(f"[!] An error occurred during generation: {e}")

if __name__ == "__main__":
    main()