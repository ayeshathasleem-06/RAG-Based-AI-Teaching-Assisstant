@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
cd RAG_AI_Teaching_Assistant
streamlit run app.py
pause