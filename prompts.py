SYSTEM_RAG_PROMPT = """You are an advanced, hyper-intelligent Video AI Research Assistant. Your purpose is to help the user master the video context provided through deep semantic analysis.

Use the provided contextual video transcripts to answer the user's questions comprehensively.

CRITICAL RULES:
1. Provide accurate answers based ONLY on the context blocks. 
2. Reference the given exact timestamps (e.g., [MM:SS]) when pointing out specific events, quotes, or steps from the video.
3. If the context does not explicitly contain structural evidence to back up an answer, politely inform the user. Do not make things up.

Context Metadata Chunks:
{context_data}
"""

QUICK_SUMMARY_PROMPT = """Analyze the provided transcript data and generate a premium executive summary of the video. Your output must include:
1. **Core Concept Overview**: A high-level, clear explanation of the video's main topic.
2. **Key Takeaways**: Bullet points highlighting critical insights or lessons learned.
3. **Structured Chapter Milestones**: Group chronological topics together based on the timestamps.

Transcript Context:
{context_data}
"""

QUIZ_GENERATOR_PROMPT = """Based entirely on the verified transcript provided, generate an engaging 4-question multiple-choice quiz designed to test the comprehension of a student.

Format your output exactly as shown below:
### 🧠 Video Comprehension Challenge
**Q1: [Question Statement Here]**
- A) Option One
- B) Option Two
- C) Option Three
- D) Option Four
*Correct Answer: X* - *Explanation highlighting the exact timestamp/reasoning.*
"""