import json
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, data_path: str):
        self.documents = self._load_documents(data_path)
        tokenized_corpus = [doc.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _load_documents(self, filepath: str) -> list:
        with open(filepath, 'r') as file:
            return json.load(file)

    def retrieve(self, query: str, top_k: int = 2) -> list:
        tokenized_query = query.lower().split()
        top_docs = self.bm25.get_top_n(tokenized_query, self.documents, n=top_k)
        return top_docs