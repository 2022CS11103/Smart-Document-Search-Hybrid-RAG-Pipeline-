"""
query_cleanup.py
-----------------
STEP 2 of the pipeline: clean up messy, spelling-mistake-filled user
questions BEFORE we search. A quick, cheap LLM call fixes typos and
makes the query more search-friendly without changing its meaning.
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.config import GROQ_API_KEY, GROQ_MODEL

_CLEANUP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You fix spelling mistakes and grammar in a user's search query. "
            "Do NOT change the meaning or add new information. "
            "Return ONLY the corrected query, nothing else.",
        ),
        ("human", "{raw_query}"),
    ]
)


def clean_query(raw_query: str) -> str:
    """Takes a possibly messy query and returns a cleaned version.
    Falls back to the original query if the LLM call fails for any reason.
    """
    try:
        llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0)
        chain = _CLEANUP_PROMPT | llm
        result = chain.invoke({"raw_query": raw_query})
        cleaned = result.content.strip()
        return cleaned if cleaned else raw_query
    except Exception as e:
        print(f"[query_cleanup] Falling back to raw query due to error: {e}")
        return raw_query


if __name__ == "__main__":
    # quick manual test
    test_query = "wat is the compny refund polcy for late deliverys"
    print("Original:", test_query)
    print("Cleaned :", clean_query(test_query))
