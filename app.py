from pathlib import Path
import streamlit as st
from rag_pipeline import process_video, answer_question

BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "videos"
VIDEO_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="RAG AI Teaching Assistant", page_icon="🎓")
st.title("RAG-Based AI Teaching Assistant")
st.write("Upload a recorded lecture, process it, and ask questions about its content.")

with st.sidebar:
    st.header("Model settings")
    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small"], index=1)
    llm_model = st.text_input("Ollama LLM model", "llama3.2")
    st.caption("Ollama must be installed and running on your laptop.")

video = st.file_uploader("Upload a lecture video", type=["mp4", "mov", "mkv", "avi", "webm"])
if video is not None:
    video_path = VIDEO_DIR / Path(video.name).name
    video_path.write_bytes(video.getbuffer())
    st.success(f"Video saved: {video_path.name}")

    if st.button("Process lecture", type="primary"):
        try:
            with st.spinner("Converting video, transcribing audio, creating chunks and embeddings..."):
                number_of_chunks = process_video(video_path, whisper_model)
            st.success(f"Processing complete. Created {number_of_chunks} searchable chunks.")
        except Exception as error:
            st.error(str(error))

st.divider()
st.subheader("Ask a question")
question = st.text_input("Example: Explain the main topic discussed in this lecture.")

if st.button("Get answer") and question.strip():
    try:
        with st.spinner("Finding relevant lecture sections and generating an answer..."):
            answer, sources = answer_question(question, llm_model)
        st.markdown("### Answer")
        st.write(answer)
        st.markdown("### Retrieved lecture sections")
        for source in sources:
            st.info(
                f"**{source['video']} | {source['start']}s–{source['end']}s**\n\n"
                f"{source['text']}"
            )
    except Exception as error:
        st.error(str(error))

st.caption("The answer is grounded in retrieved transcript sections. Verify important academic information.")
