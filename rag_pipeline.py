from pathlib import Path
import json
import shutil
import subprocess
import requests
import numpy as np
import pandas as pd
import joblib
import whisper
from sentence_transformers import SentenceTransformer

# Project folders
ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
TRANSCRIPT_DIR = ROOT / "transcripts"
CHUNK_DIR = ROOT / "chunks"
DATA_DIR = ROOT / "data"

for folder in [AUDIO_DIR, TRANSCRIPT_DIR, CHUNK_DIR, DATA_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Models
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"

_embedding_model = None


def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    return _embedding_model


def convert_video_to_mp3(video_path: Path) -> Path:
    """Extract audio from a lecture video using FFmpeg."""

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg not found. Install FFmpeg and add it to PATH."
        )

    audio_path = AUDIO_DIR / f"{video_path.stem}.mp3"

    command = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "libmp3lame",
        "-q:a", "4", str(audio_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError("FFmpeg failed:\n" + result.stderr[-1500:])

    return audio_path


def transcribe_audio(
    audio_path: Path,
    whisper_model_name: str = "base"
) -> dict:
    """Convert speech into text with timestamps using Whisper."""

    model = whisper.load_model(whisper_model_name)
    result = model.transcribe(str(audio_path), verbose=False)

    transcript = {
        "audio_file": audio_path.name,
        "language": result.get("language", "unknown"),
        "text": result.get("text", "").strip(),
        "segments": [
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "text": segment["text"].strip()
            }
            for segment in result.get("segments", [])
            if segment.get("text", "").strip()
        ]
    }

    output_file = TRANSCRIPT_DIR / f"{audio_path.stem}.json"

    output_file.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return transcript


def create_chunks(
    transcript: dict,
    video_name: str,
    max_words: int = 100
) -> list:
    """Create timestamped text chunks from transcript segments."""

    chunks = []
    current_segments = []
    current_word_count = 0

    for segment in transcript["segments"]:
        word_count = len(segment["text"].split())

        if (
            current_segments
            and current_word_count + word_count > max_words
        ):
            chunks.append(current_segments)
            current_segments = []
            current_word_count = 0

        current_segments.append(segment)
        current_word_count += word_count

    if current_segments:
        chunks.append(current_segments)

    records = []

    for index, group in enumerate(chunks):
        records.append({
            "chunk_id": f"{Path(video_name).stem}_{index:04d}",
            "video": video_name,
            "start": round(group[0]["start"], 2),
            "end": round(group[-1]["end"], 2),
            "text": " ".join(
                item["text"] for item in group
            ).strip()
        })

    return records


def create_embeddings_and_save(chunks: list) -> int:
    """Generate embeddings and save the lecture knowledge base."""

    if not chunks:
        raise ValueError(
            "No speech chunks found. Upload a video with clear speech."
        )

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dataframe = pd.DataFrame(chunks)

    dataframe["embedding"] = [
        np.asarray(vector, dtype=np.float32)
        for vector in vectors
    ]

    json_file = CHUNK_DIR / "video_chunks.json"

    json_file.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    joblib.dump(
        dataframe,
        DATA_DIR / "rag_knowledge_base.joblib"
    )

    return len(dataframe)


def process_video(
    video_path: Path,
    whisper_model_name: str = "base"
) -> int:
    """Run the complete lecture video processing pipeline."""

    audio_path = convert_video_to_mp3(video_path)

    transcript = transcribe_audio(
        audio_path,
        whisper_model_name
    )

    chunks = create_chunks(
        transcript,
        video_path.name
    )

    return create_embeddings_and_save(chunks)


def retrieve_relevant_chunks(
    question: str,
    top_k: int = 4
) -> list:
    """Retrieve the most relevant lecture chunks for a question."""

    knowledge_file = DATA_DIR / "rag_knowledge_base.joblib"

    if not knowledge_file.exists():
        raise FileNotFoundError(
            "Process a lecture video before asking questions."
        )

    dataframe = joblib.load(knowledge_file)

    if dataframe.empty:
        return []

    model = get_embedding_model()

    question_vector = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    embedding_matrix = np.vstack(
        dataframe["embedding"].to_numpy()
    )

    similarities = embedding_matrix @ question_vector

    best_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in best_indices:
        row = dataframe.iloc[int(index)]

        results.append({
            "video": row["video"],
            "start": float(row["start"]),
            "end": float(row["end"]),
            "text": row["text"],
            "score": float(similarities[index])
        })

    return results


def answer_question(
    question: str,
    llm_model: str = OLLAMA_MODEL_NAME
) -> tuple:
    """Retrieve lecture context and ask local Ollama LLM to answer."""

    if not question.strip():
        raise ValueError("Please enter a question.")

    sources = retrieve_relevant_chunks(question)

    if not sources:
        return (
            "The uploaded lecture does not contain enough information.",
            []
        )

    context = "\n\n".join(
        f"Lecture: {item['video']} | "
        f"Timestamp: {item['start']}s to {item['end']}s\n"
        f"Content: {item['text']}"
        for item in sources
    )

    prompt = f"""
You are an educational AI teaching assistant.

Answer the student's question using only the lecture context below.
If the answer is not available in the context, say that the uploaded
lecture does not contain enough information.
Do not invent facts.
Use simple language.

LECTURE CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": llm_model,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json().get("response", "").strip()

        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")

    except requests.RequestException as error:
        raise RuntimeError(
            f"Could not connect to Ollama or find model '{llm_model}'. "
            f"Check that Ollama is running and execute "
            f"'ollama pull {llm_model}'. Details: {error}"
        ) from error

    return answer, sources
