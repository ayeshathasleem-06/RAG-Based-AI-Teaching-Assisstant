# RAG-Based AI Teaching Assistant

A starter implementation of a video-lecture question-answering assistant.

## Pipeline

1. Upload an educational video.
2. Convert video audio to MP3 using FFmpeg.
3. Transcribe audio with Whisper and keep timestamps.
4. Divide transcript segments into chunks with metadata.
5. Create text embeddings using Sentence Transformers.
6. Store chunk information in a Pandas DataFrame and save it with Joblib.
7. Retrieve the most relevant chunks for a student's question.
8. Send the retrieved context to a local Ollama LLM to generate an answer.

## Setup (Windows + VS Code)

Use Python 3.11 if possible. Some machine-learning dependencies may not support every Python version.

### Create a virtual environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Install FFmpeg

Install FFmpeg and make sure it is available in PATH:

```bash
ffmpeg -version
```

### Install Ollama and its model

Install Ollama, then run:

```bash
ollama pull llama3.2
```

Keep Ollama running.

### Start the application

```bash
streamlit run app.py
```

Open the local address printed in the terminal, upload a short lecture video, process it, and ask a question.

## GitHub

Create an empty repository on GitHub, then run these commands from this project folder:

```bash
git init
git add .
git commit -m "Initial RAG AI Teaching Assistant project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your actual repository URL.

Do not upload lecture videos, audio, transcripts, or generated embedding files. They may be large or copyrighted/private.

## Notes

This is a starter implementation based on the CodeWithHarry lesson titles visible in the user's screenshots. It follows the visible topics, but it is not a copy of the instructor's private source code. The exact embedding model and LLM choices are implementation choices for this starter version.
