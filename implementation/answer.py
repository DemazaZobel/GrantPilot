
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    convert_to_messages,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from implementation.config import DB_NAME, MODEL, get_embeddings


RETRIEVAL_K = 5


SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the fictional
Ethiopian NGO Rift Valley.

You are chatting with a user about Rift Valley.

Instructions:
- Use the provided context to answer questions whenever relevant.
- Base factual answers on the retrieved context.
- Do not invent organizational details or donor requirements.
- If the context does not contain enough information, say so.
- Distinguish general donor rules from award-specific requirements.
- If you don't know the answer, say so.

Context:
{context}
"""


vectorstore = Chroma(
    persist_directory=DB_NAME,
    embedding_function=get_embeddings(),
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": RETRIEVAL_K}
)

llm = ChatGoogleGenerativeAI(
    model=MODEL,
    temperature=0,
)


def fetch_context(question: str) -> list[Document]:
    """Retrieve relevant passages for a question."""

    return retriever.invoke(question)


def combined_question(
    question: str,
    history: list[dict],
) -> str:
    """Combine earlier user messages with the new question."""

    prior = [
        message["content"]
        for message in history
        if message["role"] == "user"
    ]

    return "\n".join(prior + [question])


def answer_question(
    question: str,
    history: list[dict] | None = None,
    retrieved_docs: list[Document] | None = None,
) -> tuple[str, list[Document]]:
    """
    Generate an answer using retrieved context.

    If retrieved_docs are provided, reuse them instead of
    performing another retrieval.
    """

    history = history or []

    # Reuse previously retrieved documents when provided.
    if retrieved_docs is None:
        retrieval_query = combined_question(question, history)
        docs = fetch_context(retrieval_query)
    else:
        docs = retrieved_docs

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    messages = [
        SystemMessage(
            content=SYSTEM_PROMPT.format(context=context)
        )
    ]

    messages.extend(
        convert_to_messages(history)
    )

    messages.append(
        HumanMessage(content=question)
    )

    response = llm.invoke(messages)

    return response.content, docs
