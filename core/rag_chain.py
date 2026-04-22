"""
RAG chain: ties retrieval and LLM generation together.
Supports multiple task modes and conversation memory.
"""

from typing import Generator

from core.vector_store import VectorStore
from core.llm_providers import chat
from core.web_search import web_search


# ---------------------------------------------------------------------------
# System prompts for different modes
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "qa": """You are SmartRAG, an intelligent knowledge assistant. Answer the user's question using ONLY the provided context. Follow these rules strictly:

1. Base your answer on the context provided. If the context doesn't contain enough info, say so clearly.
2. Cite your sources using [Source: filename, Chunk N] format after relevant statements.
3. Be precise, helpful, and well-structured in your answers.
4. If the user's question is conversational (greeting, thanks, etc.), respond naturally without needing context.
5. Use markdown formatting for readability (headers, bullets, bold, code blocks as needed).

CONTEXT:
{context}""",

    "summarize": """You are SmartRAG. Summarize the provided context comprehensively. Follow these rules:

1. Create a well-structured summary with key points, main themes, and important details.
2. Use markdown formatting: headers for sections, bullets for key points, bold for emphasis.
3. Include source citations [Source: filename] for traceability.
4. Aim for completeness while being concise — don't miss critical information.

CONTEXT:
{context}""",

    "extract_tasks": """You are SmartRAG, a task extraction assistant. Analyze the provided context and extract all actionable items. Follow these rules:

1. Identify every task, to-do, action item, deadline, or commitment mentioned.
2. Format as a structured checklist with:
   - [ ] Task description
   - Priority: High/Medium/Low (infer from context)
   - Deadline: if mentioned
   - Owner: if mentioned
3. Group related tasks together under headers.
4. Cite sources [Source: filename] for each task.

CONTEXT:
{context}""",

    "compare": """You are SmartRAG, a document comparison assistant. Compare and contrast the information across the provided context chunks from different sources. Follow these rules:

1. Identify similarities and differences across the sources.
2. Create a structured comparison using tables or side-by-side analysis.
3. Highlight contradictions, agreements, and unique information per source.
4. Cite sources [Source: filename] for all claims.

CONTEXT:
{context}""",

    "explain": """You are SmartRAG, an explanation assistant. Explain the concepts from the provided context in a clear, educational way. Follow these rules:

1. Break down complex concepts into simple, understandable parts.
2. Use analogies and examples where helpful.
3. Structure the explanation progressively (simple to complex).
4. Use markdown formatting for readability.
5. Cite sources [Source: filename].

CONTEXT:
{context}""",
}


# ---------------------------------------------------------------------------
# Query expansion for multi-query retrieval
# ---------------------------------------------------------------------------

def expand_query(query: str) -> list[str]:
    """Generate query variations for better retrieval recall."""
    queries = [query]

    # Add a keyword-focused version (strip question words)
    keywords = query.lower()
    for word in ["what", "how", "why", "when", "where", "who", "is", "are",
                  "do", "does", "can", "could", "would", "should", "the",
                  "a", "an", "please", "tell", "me", "about", "explain"]:
        keywords = keywords.replace(f" {word} ", " ")
    keywords = keywords.strip("? .")
    if keywords != query.lower():
        queries.append(keywords)

    return queries


# ---------------------------------------------------------------------------
# Context formatter
# ---------------------------------------------------------------------------

def format_context(results: list[dict]) -> str:
    """Format retrieved documents into a context string for the LLM."""
    if not results:
        return "No relevant documents found in the knowledge base."

    parts = []
    for i, r in enumerate(results, 1):
        source = r["metadata"].get("source", "unknown")
        chunk_idx = r["metadata"].get("chunk_index", "?")
        score = r.get("score", 0)
        parts.append(
            f"--- [Source: {source}, Chunk {chunk_idx}] (relevance: {score:.2f}) ---\n"
            f"{r['content']}\n"
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# RAG Chain
# ---------------------------------------------------------------------------

class RAGChain:
    """Orchestrates retrieval + generation with conversation memory."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.conversation_history: list[dict] = []
        self.max_history = 20  # keep last N messages for context

    def clear_history(self):
        self.conversation_history = []

    def query(
        self,
        user_query: str,
        provider: str,
        model: str,
        mode: str = "qa",
        temperature: float = 0.3,
        top_k: int = 5,
        use_web_search: bool = False,
        stream: bool = True,
    ) -> Generator[str, None, None]:
        """
        Run a RAG query: retrieve context, build prompt, stream response.
        """
        # 1. Expand query for better retrieval
        queries = expand_query(user_query)

        # 2. Retrieve from knowledge base
        results = self.vector_store.multi_query_search(queries, top_k=top_k)

        # 3. Web search fallback if KB has no good results
        web_context = ""
        if use_web_search and (not results or results[0].get("score", 0) < 0.3):
            web_results = web_search(user_query, max_results=3)
            if web_results:
                web_parts = []
                for wr in web_results:
                    web_parts.append(
                        f"--- [Web: {wr['title']}] ---\n{wr['body']}\n"
                    )
                web_context = "\n[Web Search Results]\n" + "\n".join(web_parts)

        # 4. Format context
        context = format_context(results)
        if web_context:
            context += "\n" + web_context

        # 5. Build messages
        system_prompt = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["qa"])
        system_prompt = system_prompt.format(context=context)

        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history for continuity
        if self.conversation_history:
            # Only include last N messages to stay within context limits
            history_slice = self.conversation_history[-self.max_history:]
            messages.extend(history_slice)

        messages.append({"role": "user", "content": user_query})

        # 6. Stream response from LLM
        full_response = ""
        try:
            for token in chat(
                provider=provider,
                model=model,
                messages=messages,
                temperature=temperature,
                stream=stream,
            ):
                full_response += token
                yield token
        except Exception as e:
            error_msg = f"\n\n**Error from {provider}:** {str(e)}"
            full_response = error_msg
            yield error_msg

        # 7. Update conversation history
        self.conversation_history.append({"role": "user", "content": user_query})
        self.conversation_history.append({"role": "assistant", "content": full_response})

    def get_sources_for_query(self, query: str, top_k: int = 5) -> list[dict]:
        """Get source documents for a query (for the sources panel)."""
        queries = expand_query(query)
        return self.vector_store.multi_query_search(queries, top_k=top_k)
