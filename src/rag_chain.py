"""
rag_chain.py
------------
Ties everything together end-to-end:

  user question
      -> clean_query()               (fix typos)
      -> hybrid retriever             (keyword + vector search)
      -> Cohere rerank                (keep top 5 best chunks)
      -> LLM                          (write final answer using ONLY those chunks)

This is the function your app (CLI, Streamlit, API) should call.
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from typing import Optional
from qdrant_client import QdrantClient

from src.config import GROQ_API_KEY, GROQ_MODEL, COLLECTION_NAME
from src.query_cleanup import clean_query
from src.hybrid_retriever import build_hybrid_retriever

_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions about the user's documents. "
            "Answer ONLY using the provided context. If the answer isn't in the context, "
            "say you don't have enough information — do not make things up. "
            "Cite the source filename(s) you used at the end of your answer.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        ),
    ]
)


def _format_context(docs) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


class SmartDocSearch:
    """Loads the retriever once, then can answer many questions cheaply."""

    def __init__(self, client: Optional[QdrantClient] = None, collection_name: str = COLLECTION_NAME):
        self.retriever = build_hybrid_retriever(client=client, collection_name=collection_name)
        self.llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0)
        self.chain = _ANSWER_PROMPT | self.llm | StrOutputParser()

    def ask(self, raw_question: str) -> dict:
        cleaned_question = clean_query(raw_question)
        retrieved_docs = self.retriever.invoke(cleaned_question)
        context = _format_context(retrieved_docs)
        answer = self.chain.invoke({"context": context, "question": cleaned_question})

        return {
            "original_question": raw_question,
            "cleaned_question": cleaned_question,
            "answer": answer,
            "sources": [doc.metadata.get("source", "unknown") for doc in retrieved_docs],
        }


if __name__ == "__main__":
    bot = SmartDocSearch()
    result = bot.ask("wat is the refund polcy for late deliverys")
    print("\nCleaned question:", result["cleaned_question"])
    print("\nAnswer:\n", result["answer"])
    print("\nSources:", result["sources"])
