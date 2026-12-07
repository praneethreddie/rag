from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from app.config import settings
from app.ingest import get_vectorstore


SYSTEM_PROMPT = """You are a grounded document Q&A assistant.
Answer the user's question using ONLY the provided context blocks below.
Rules:
1. Cite source numbers inline like [Source 1] when making claims.
2. If the provided context does not contain enough information to answer the question, respond strictly with:
   "I could not find enough information in the uploaded documents to answer that question."
3. Do not rely on prior knowledge or extrapolate beyond the text.

Context:
{context}
"""


def query_documents(question: str, top_k: int = settings.top_k) -> dict:
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(question, k=top_k)

    if not results:
        return {
            "answer": "No documents have been indexed yet. Please ingest a PDF first.",
            "citations": [],
        }

    context_blocks = []
    citations = []

    for idx, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        clean_snippet = doc.page_content.replace("\n", " ").strip()

        context_blocks.append(
            f"[Source {idx} | File: {source} | Page: {page}]\n{doc.page_content}"
        )
        citations.append(
            {
                "source_id": idx,
                "source": source,
                "page": page,
                "relevance_score": round(float(score), 4),
                "snippet": clean_snippet[:240] + ("..." if len(clean_snippet) > 240 else ""),
            }
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "context": "\n\n---\n\n".join(context_blocks),
            "question": question,
        }
    )

    return {
        "answer": response.content,
        "citations": citations,
    }