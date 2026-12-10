"""RAG-based Medical Diagnosis Agent - Streamlit App."""

import streamlit as st
import sys
import os

# Page config (Must be the first Streamlit command)
st.set_page_config(
    page_title="RAG Clinical Medical Diagnosis Agent",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup paths
current_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(current_dir)
voice_chatbot_dir = os.path.join(parent_dir, "voice_chatbot")

sys.path.insert(0, parent_dir)
sys.path.insert(0, voice_chatbot_dir)

try:
    from voice_chatbot.rag_agent import RAGMedicalAgent, MedicalKnowledgeBase
    from voice_chatbot.speech import SpeechService
    IMPORT_SUCCESS = True
except ImportError as e:
    st.error(f"[ERROR] Import Error: {e}")
    IMPORT_SUCCESS = False

# Custom CSS for Premium Design
st.markdown("""
    <style>
    .stApp {
        background-color: #FAFAFB;
    }
    .main-title {
        color: #1E293B;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        color: #64748B;
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .diagnosis-box {
        border: 1px solid #E2E8F0;
        padding: 20px;
        border-radius: 12px;
        background-color: #FFFFFF;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        color: #1E293B;
    }
    .diagnosis-box h3 {
        margin-top: 0;
        color: #0F172A;
    }
    .sidebar-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .source-box {
        background-color: #F1F5F9;
        border-left: 4px solid #3B82F6;
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 10px;
        font-size: 0.9rem;
        color: #334155;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🏥 Clinical RAG Consultation Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Verify & structure natural clinical solutions with localized medical knowledge bases</div>', unsafe_allow_html=True)

if not IMPORT_SUCCESS:
    st.error("❌ Failed to load required modules. Please check the installation.")
    st.stop()

# Initialize session state
if "agent" not in st.session_state:
    st.session_state.agent = None
if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "requested_model" not in st.session_state:
    st.session_state.requested_model = None
if "requested_use_ollama" not in st.session_state:
    st.session_state.requested_use_ollama = None

# Paths
KB_DIR = os.path.join(parent_dir, "voice_chatbot", "vector_kb_faiss")

@st.cache_resource
def load_faiss_kb(kb_dir):
    """Load FAISS RAG knowledge base with caching."""
    kb = MedicalKnowledgeBase(kb_dir=kb_dir)
    if kb.index is not None:
        return kb
    return None

# Sidebar configurations
with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.subheader("Ollama Model Configuration")
    selected_model = st.selectbox(
        "Select Specialized Medical Model:",
        options=["qwen2.5:0.5b", "biomistral", "meditron"],
        index=0,
        help="qwen2.5:0.5b: Fast local model (installed). biomistral/meditron: Medical models (if pulled in Ollama)."
    )
    
    use_ollama = st.checkbox("Enable Ollama (Local LLM)", value=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.subheader("Data Sources")
    st.markdown("""
    - **HealthCareMagic-100k**
    - **iCliniq Medical QA**
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Auto-load FAISS knowledge base
kb = load_faiss_kb(KB_DIR)
if kb:
    if (st.session_state.agent is None or 
        st.session_state.requested_model != selected_model or 
        st.session_state.requested_use_ollama != use_ollama):
        st.session_state.agent = RAGMedicalAgent(kb, use_ollama=use_ollama, model_name=selected_model)
        st.session_state.requested_model = selected_model
        st.session_state.requested_use_ollama = use_ollama
    
    st.sidebar.success(f"✅ **FAISS RAG READY** - {len(kb.documents)} cases indexed")
else:
    st.sidebar.error("❌ FAISS Knowledge base not found. Please run `voice_chatbot/build_vector_kb.py` first.")
    st.error("⚠️ FAISS index files missing! Please execute the indexing script first to build the knowledge base.")

# Main interface
if st.session_state.agent:
    tab1, tab2, tab3 = st.tabs(["💬 Text Consultation", "🎤 Voice Consultation", "📋 Report"])
    
    # TAB 1: TEXT CONSULTATION
    with tab1:
        st.header("Text-Based Medical Consultation")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            symptoms = st.text_area(
                "Describe your symptoms:",
                placeholder="E.g., 'I have a severe cold and high temperature'",
                height=120
            )
        
        with col2:
            st.write("")
            st.write("")
            analyze_btn = st.button("🔍 Analyze Symptoms", use_container_width=True, type="primary")
            clear_btn = st.button("🔄 Reset Chat", use_container_width=True)
        
        if clear_btn:
            st.session_state.agent.reset_conversation()
            st.session_state.conversation = []
            st.rerun()
        
        if analyze_btn and symptoms.strip():
            with st.spinner("🤖 Simulating patient input & searching vector KB..."):
                result = st.session_state.agent.generate_with_rag(symptoms, force_model=selected_model)
            
            st.session_state.conversation.append({
                "role": "user",
                "content": symptoms
            })
            
            # Display diagnosis
            st.markdown("### 🩺 Diagnosis Results")
            col1_diag, col2_diag, col3_diag, col4_diag = st.columns([2, 1, 1, 1])
            
            with col1_diag:
                st.markdown(f"""
                <div class="diagnosis-box">
                <h4>Suggested Condition:</h4>
                <h3>{result['diagnosis']}</h3>
                <p style="margin: 0; color: #64748B;">Validated via: {result.get('model_used', 'RAG Context')}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2_diag:
                st.metric("RAG Confidence", f"{result['confidence']:.1f}%")
            
            with col3_diag:
                danger_color = result.get('danger_color', '#FFD700')
                severity = result.get('severity_level', 'MODERATE')
                st.markdown(f"""
                <div style="text-align: center; border: 1px solid #E2E8F0; padding: 15px; border-radius: 12px; background-color: white; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">
                <p style="margin: 0 0 10px 0; font-weight: bold; color: #64748B;">Risk Level</p>
                <div style="width: 40px; height: 40px; background-color: {danger_color}; 
                border-radius: 50%; margin: auto; border: 2px solid #FFF; box-shadow: 0 0 8px {danger_color};"></div>
                <p style="margin-top: 10px; margin-bottom: 0; font-weight: bold; color: {danger_color};">{severity}</p>
                </div>
                """, unsafe_allow_html=True)
                
            with col4_diag:
                st.metric("Inference Latency", f"{result.get('latency_seconds', 0.0)}s")
            
            # Display full explanation
            st.markdown("### 📋 Formatted Medical Advice")
            st.markdown(result['explanation'])
            
            # Show retrieved sources
            with st.expander("📚 Retrieved Knowledge Base QA pairs"):
                st.info(f"✅ Retrieved {result['retrieved_sources']} matching clinical instances from the vector database:")
                retrieved_docs = kb.retrieve(symptoms, top_k=3)
                for doc in retrieved_docs:
                    meta = doc["metadata"]
                    st.markdown(f"""
                    <div class="source-box">
                    <strong>Source:</strong> {meta['source']}<br/>
                    <strong>Patient symptoms described:</strong> {meta['question']}<br/>
                    <strong>Recommended doctor action:</strong> {meta['answer']}
                    </div>
                    """, unsafe_allow_html=True)
    
    # TAB 2: VOICE CONSULTATION
    with tab2:
        st.header("Voice-Based Medical Consultation")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("🎙️ Speak your symptoms clearly. Click the mic button to start.")
            audio_value = st.audio_input("Microphone Input")
            
            if audio_value:
                with st.spinner("🤖 Processing Voice & Querying Vector DB..."):
                    try:
                        import speech_recognition as sr
                        recognizer = sr.Recognizer()
                        with sr.AudioFile(audio_value) as source:
                            audio_data = recognizer.record(source)
                        
                        user_voice = recognizer.recognize_google(audio_data)
                        
                        if user_voice:
                            st.success(f"✅ Transcribed Voice: **{user_voice}**")
                            result = st.session_state.agent.generate_with_rag(user_voice, force_model=selected_model)
                            
                            st.markdown(f"**Diagnosis:** {result['diagnosis']}")
                            st.markdown(result['explanation'])
                            
                            try:
                                SpeechService().speak(result['diagnosis'])
                            except Exception as e:
                                print(f"TTS warning: {e}")
                    except sr.UnknownValueError:
                        st.error("❌ Speech recognition could not understand the audio. Try again.")
                    except Exception as e:
                        st.error(f"❌ Voice processing error: {str(e)}")
        
        with col2:
            if st.button("🔄 Clear Consultation", key="voice_clear", use_container_width=True):
                st.session_state.agent.reset_conversation()
                st.session_state.conversation = []
                st.rerun()
    
    # TAB 3: REPORT
    with tab3:
        st.header("📋 Consultation History")
        
        if st.session_state.agent.conversation_history:
            for entry in st.session_state.agent.conversation_history:
                if entry['role'] == 'user':
                    st.markdown(f"👤 **Patient:** {entry['content']}")
                else:
                    model_lbl = entry.get('model_used', 'Local RAG')
                    st.markdown(f"🤖 **Agent (Model: {model_lbl}):**")
                    st.markdown(entry['content'])
                    st.markdown("---")
        else:
            st.info("No consultation data yet. Start a consultation to see history.")

else:
    st.warning("⚠️ RAG Agent not initialized. Ensure your FAISS index files are built.")

# Footer
st.markdown("---")
st.markdown("""
**⚠️ MEDICAL DISCLAIMER:** This is an AI-assisted consultation tool, NOT a replacement for professional medical diagnosis. 
Always consult qualified healthcare professionals for accurate medical advice and treatment.
""")
