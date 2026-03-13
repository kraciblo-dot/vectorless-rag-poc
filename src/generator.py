import os
import google.generativeai as genai

class LLMGenerator:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from environment variables.")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    def generate_answer(self, query: str, context_docs: list) -> str:
        context_text = "\n- ".join(context_docs)
        
        prompt = f"""
        You are a helpful assistant. Use the following retrieved context to answer the user's question. 
        If the answer is not contained in the context, say "I don't have enough information to answer that."

        Context:
        - {context_text}

        Question: {query}
        
        Answer:
        """
        
        response = self.model.generate_content(prompt)
        return response.text.strip()