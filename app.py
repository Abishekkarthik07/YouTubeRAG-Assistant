import streamlit as st
import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from gpt4all import GPT4All
import re

# Page config
st.set_page_config(
    page_title="YouTube Video Q&A",
    page_icon="🎥",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the local LLM model (cached to avoid reloading)"""
    MODEL_NAME = "Meta-Llama-3-8B-Instruct.Q4_0.gguf"
    try:
        llm = GPT4All(model_name=MODEL_NAME)
        return llm
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


@st.cache_resource
def load_embeddings():
    """Load embedding model (cached)"""
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        return embeddings
    except Exception as e:
        st.error(f"Error loading embeddings: {str(e)}")
        return None


def extract_video_id(url_or_id):
    """Extract video ID from YouTube URL or return as-is if already an ID"""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([a-zA-Z0-9_-]{11})',
        r'^([a-zA-Z0-9_-]{11})$'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    return None


def fetch_transcript(video_id):
    """Fetch transcript from YouTube video"""
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(
            video_id, 
            languages=["en"]
        )
        transcript = " ".join(
            chunk["text"].replace("\n", " ") 
            for chunk in transcript_list
        )
        return transcript, None
    except TranscriptsDisabled:
        return None, "Captions are disabled for this video."
    except NoTranscriptFound:
        return None, "No English transcript found for this video."
    except Exception as e:
        return None, f"Error fetching transcript: {str(e)}"


def create_vector_store(transcript, embeddings):
    """Create FAISS vector store from transcript"""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        chunks = splitter.create_documents([transcript])
        
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": 4}
        )
        return retriever, len(chunks)
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None, 0


def generate_answer(llm, retriever, question):
    """Generate answer using RAG pipeline"""
    try:
        # Retrieve relevant documents
        retrieved_docs = retriever.invoke(question)
        context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
        
        # Create prompt
        prompt_template = """You are a helpful assistant.
Answer ONLY using the provided transcript context.
If the context is insufficient, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""
        
        final_prompt = prompt_template.format(
            context=context_text, 
            question=question
        )
        
        # Generate response
        response = llm.generate(final_prompt, max_tokens=300)
        return response, retrieved_docs
    except Exception as e:
        return f"Error generating answer: {str(e)}", []


# Main app
def main():
    st.markdown('<p class="main-header">🎥 YouTube Video Q&A Assistant</p>', 
                unsafe_allow_html=True)
    st.markdown("Ask questions about any YouTube video with captions enabled!")
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Model Info")
        st.info("""
        **LLM Model:**  
        Meta-Llama-3-8B-Instruct
        
        **Embeddings:**  
        all-MiniLM-L6-v2
        
        **Vector Store:**  
        FAISS
        """)
        
        st.header("ℹ️ How to Use")
        st.markdown("""
        1. Enter a YouTube URL or Video ID
        2. Wait for transcript to load
        3. Ask questions about the video
        4. Get AI-powered answers!
        """)
    
    # Initialize session state
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'video_id' not in st.session_state:
        st.session_state.video_id = None
    if 'transcript_loaded' not in st.session_state:
        st.session_state.transcript_loaded = False
    
    # Load models
    with st.spinner("🔄 Loading AI models..."):
        llm = load_model()
        embeddings = load_embeddings()
    
    if llm is None or embeddings is None:
        st.error("Failed to load models. Please check your installation.")
        return
    
    st.success("✅ Models loaded successfully!")
    
    # Video input section
    st.header("1️⃣ Load YouTube Video")
    col1, col2 = st.columns([3, 1])
    
    with col1:
        video_input = st.text_input(
            "Enter YouTube URL or Video ID:",
            placeholder="https://www.youtube.com/watch?v=VIDEO_ID or VIDEO_ID",
            help="Paste a YouTube URL or just the 11-character video ID"
        )
    
    with col2:
        load_button = st.button("🔍 Load Video", type="primary", use_container_width=True)
    
    # Load transcript when button is clicked
    if load_button and video_input:
        video_id = extract_video_id(video_input)
        
        if not video_id:
            st.error("❌ Invalid YouTube URL or Video ID")
        else:
            with st.spinner("📥 Fetching transcript..."):
                transcript, error = fetch_transcript(video_id)
                
                if error:
                    st.error(f"❌ {error}")
                    st.session_state.transcript_loaded = False
                elif not transcript.strip():
                    st.error("❌ Transcript is empty")
                    st.session_state.transcript_loaded = False
                else:
                    with st.spinner("🧩 Creating vector store..."):
                        retriever, num_chunks = create_vector_store(transcript, embeddings)
                        
                        if retriever:
                            st.session_state.retriever = retriever
                            st.session_state.video_id = video_id
                            st.session_state.transcript_loaded = True
                            
                            st.success(f"✅ Video loaded! Created {num_chunks} text chunks.")
                            
                            # Display video
                            st.video(f"https://www.youtube.com/watch?v={video_id}")
    
    # Show current loaded video
    if st.session_state.transcript_loaded:
        st.info(f"📺 Current video: `{st.session_state.video_id}`")
    
    # Q&A section
    st.header("2️⃣ Ask Questions")
    
    if not st.session_state.transcript_loaded:
        st.warning("⚠️ Please load a video first to start asking questions.")
    else:
        question = st.text_area(
            "Enter your question:",
            placeholder="What is this video about?",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            ask_button = st.button("🚀 Get Answer", type="primary", use_container_width=True)
        
        # Example questions
        with st.expander("💡 Example Questions"):
            examples = [
                "What is the main topic of this video?",
                "Can you summarize the key points?",
                "What specific technologies are mentioned?",
                "Are there any statistics or numbers mentioned?"
            ]
            for ex in examples:
                if st.button(ex, key=ex):
                    question = ex
                    ask_button = True
        
        # Generate answer
        if ask_button and question:
            with st.spinner("🤔 Thinking..."):
                answer, docs = generate_answer(
                    llm, 
                    st.session_state.retriever, 
                    question
                )
                
                st.subheader("💡 Answer")
                st.write(answer)
                
                # Show retrieved context
                if docs:
                    with st.expander("📄 View Retrieved Context"):
                        for i, doc in enumerate(docs, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(doc.page_content[:500] + "...")
                            st.divider()


if __name__ == "__main__":
    main()