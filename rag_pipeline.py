import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from prompts import SYSTEM_RAG_PROMPT, QUICK_SUMMARY_PROMPT, QUIZ_GENERATOR_PROMPT
from youtube_utils import YouTubeProcessor

class VideoRAGPipeline:
    def __init__(self):
        # Initializing fast cloud execution endpoints using Llama 3
        self.llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.1-8b-instant",
            temperature=0.2
        )

    def optimize_user_query(self, query: str, history_context: list) -> str:
        """Query Rewriter: Restructures ambiguous follow-up phrasing into context-independent strings."""
        if not history_context:
            return query
        
        rewriter_prompt = (
            f"Given the following dialogue sequence, re-write the current user query "
            f"to create a clear, standalone search query. Do not answer it.\n\n"
            f"History: {str(history_context[-2:])}\n"
            f"Current Query: {query}"
        )
        try:
            optimized_res = self.llm.invoke([HumanMessage(content=rewriter_prompt)])
            return optimized_res.content.strip()
        except Exception:
            return query

    def generate_streaming_response(self, query: str, context_blocks: list):
        """Assembles context wrappers and yields atomic string streams to power live UI typing effects."""
        formatted_context = ""
        for block in context_blocks:
            timestamp = YouTubeProcessor.format_timestamp(block['start'])
            formatted_context += f"\n[{timestamp}] {block['text']}\n"

        messages = [
            SystemMessage(content=SYSTEM_RAG_PROMPT.format(context_data=formatted_context)),
            HumanMessage(content=query)
        ]
        
        for chunk in self.llm.stream(messages):
            yield chunk.content

    def generate_static_insight(self, context_blocks: list, feature_type: str = "summary") -> str:
        """Generates complex structured notes, summaries, or interactive quizzes."""
        text_dump = " ".join([f"[{b['start']}] {b['text']}" for b in context_blocks[:150]]) # Window limits protection
        
        prompt_map = {
            "summary": QUICK_SUMMARY_PROMPT,
            "quiz": QUIZ_GENERATOR_PROMPT
        }
        
        messages = [HumanMessage(content=prompt_map.get(feature_type, QUICK_SUMMARY_PROMPT).format(context_data=text_dump))]
        res = self.llm.invoke(messages)
        return res.content