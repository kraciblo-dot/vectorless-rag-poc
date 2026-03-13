from src.retriever import BM25Retriever
from src.generator import LLMGenerator

class VectorlessRAG:
    def __init__(self, data_path: str):
        self.retriever = BM25Retriever(data_path)
        self.generator = LLMGenerator()

    def ask(self, query: str) -> str:
        print(f"\n[!] Question: {query}")
        
        # Retrieve relevant documents (Vectorless)
        retrieved_docs = self.retriever.retrieve(query, top_k=2)
        print(f"[*] Retrieved Context: {retrieved_docs}")
        
        # Generate answer
        answer = self.generator.generate_answer(query, retrieved_docs)
        print(f"[>] Answer: {answer}\n")
        
        return answer