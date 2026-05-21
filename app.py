import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv

# Initialize local environmental configurations 
load_dotenv()

st.set_page_config(
    page_title="AI Video Assistant - YouTube RAG",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom Glassmorphism Theme Layer Injection
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 25px;
        margin-bottom: 20px;
    }
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif;
    }
    </style>
""", unsafe_allow_html=True)

# Lazy instantiation of structural RAG utilities across runtime execution loops
if 'yt_proc' not in st.session_state:
    from youtube_utils import YouTubeProcessor
    from pinecone_utils import VectorDBManager
    from rag_pipeline import VideoRAGPipeline
    st.session_state.yt_proc = YouTubeProcessor()
    st.session_state.db_mgr = VectorDBManager()
    st.session_state.rag_pipe = VideoRAGPipeline()

# Define state variables for background conversation loops
if 'chat_history' not in st.session_state: st.session_state.chat_history = []
if 'current_video_id' not in st.session_state: st.session_state.current_video_id = None
if 'cached_transcript' not in st.session_state: st.session_state.cached_transcript = None

# Header Block Layout Render Element
st.markdown("<div class='glass-card'><h1>🎬 AI Video Assistant</h1><p style='color:#94a3b8;'>Transform any YouTube long-form video into an interactive, timestamp-aware learning experience instantly using Serverless RAG.</p></div>", unsafe_allow_html=True)

# Sidebar Configuration Control Window
with st.sidebar:
    st.markdown("### 🛠️ Controls & Core Configuration")
    video_url = st.text_input("YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=...")
    
    process_btn = st.button("Process & Index Video")
    
    st.markdown("---")
    st.markdown("### 🧠 Interactive Learning Utilities")
    gen_summary = st.button("📝 Generate Executive Summary")
    gen_quiz = st.button("🧠 Build Video Quiz")

# Video conversion and metadata embedding pipeline loop trigger
if process_btn and video_url:
    try:
        with st.spinner("Analyzing audio tracking patterns, compiling transcripts..."):
            v_id = st.session_state.yt_proc.extract_video_id(video_url)
            st.session_state.current_video_id = v_id
            
            # Extract transcript via processor utilities
            transcript_data = st.session_state.yt_proc.get_transcript(video_url)
            st.session_state.cached_transcript = transcript_data
            
            # Ingest text vectors directly into the Pinecone Serverless Database Index
            st.session_state.db_mgr.upsert_transcript(transcript_data, v_id)
            st.success("Indexing complete! The database is primed. Let's chat.")
    except Exception as error_msg:
        st.error(f"Processing Error Encountered: {str(error_msg)}")

# Workspace Partition Layout - Split Window Dashboard Viewports
col_chat, col_insights = st.columns([1.2, 0.8])

with col_chat:
    st.markdown("### 💬 Conversational RAG Sandbox")
    
    # Render multi-turn conversations on loop cycles
    for idx, chat in enumerate(st.session_state.chat_history):
        message(chat["content"], is_user=chat["is_user"], key=f"msg_{idx}")

    user_query = st.chat_input("Ask anything about the video content...")

    if user_query:
        if not st.session_state.current_video_id:
            st.warning("Please submit and index a valid YouTube video link first.")
        else:
            # Append human query message state structures
            st.session_state.chat_history.append({"content": user_query, "is_user": True})
            
            # Execute contextual alignment optimization checks on query records
            optimized_query = st.session_state.rag_pipe.optimize_user_query(user_query, st.session_state.chat_history)
            matches = st.session_state.db_mgr.query_similarity(optimized_query, st.session_state.current_video_id)
            
            # Stream live token responses straight into the active browser layout view
            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                complete_string = ""
                
                for output_atom in st.session_state.rag_pipe.generate_streaming_response(optimized_query, matches):
                    complete_string += output_atom
                    response_placeholder.markdown(complete_string)
                
                st.session_state.chat_history.append({"content": complete_string, "is_user": False})
                st.rerun()

with col_insights:
    st.markdown("### 📊 Extracted Video Insights")
    
    if gen_summary:
        if st.session_state.cached_transcript:
            with st.spinner("Generating executive summary blocks..."):
                summary_output = st.session_state.rag_pipe.generate_static_insight(st.session_state.cached_transcript, "summary")
                st.markdown(f"<div class='glass-card'>{summary_output}</div>", unsafe_allow_html=True)
        else:
            st.info("Load and index a video first to unlock summary generations.")
            
    if gen_quiz:
        if st.session_state.cached_transcript:
             with st.spinner("Compiling evaluation criteria fields..."):
                quiz_output = st.session_state.rag_pipe.generate_static_insight(st.session_state.cached_transcript, "quiz")
             st.markdown(f"<div class='glass-card'>{quiz_output}</div>", unsafe_allow_html=True) # <-- Fixed!
    else:
        st.info("Load a video first to extract interactive evaluations.")