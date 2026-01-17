# Sentinel: AI Active Interviewer

Sentinel is an autonomous, voice-first AI interviewing system that interviews candidates about their coding projects in real-time. It perceives both **Audio** (via Microphone) and **Visual Context** (via Screen Capture) to ask relevant, deep technical questions.

## Features

- **Voice-First Interaction**: Speak naturally to the AI. It listens continuously.
- **Visual Awareness**: The AI "sees" your screen (code, slides, architecture diagrams) to generate context-aware questions.
- **Agenda Detection**: Automatically detects when you are presenting an agenda and captures high-resolution context.
- **Real-Time Summarization**: Compresses visual and audio history into concise summaries for the LLM.
- **Adaptive Interview Flow**:
  - Starts with project context.
  - Asks 5 technical questions based on your answers and screen content.
  - Generates a final feedback report (Technical Depth, Clarity, Originality, Implementation).
- **Always-On Architecture**: The STT (Speech-to-Text) pipeline runs continuously on the server, robust to client disconnects.

## Architecture

- **Backend**: FastAPI (Python)
- **Agent**: LangGraph (Stateful interview logic)
- **LLM**: Groq API (Llama 3.3 70B Versatile) for ultra-fast inference.
- **STT**: Groq Whisper (Large V3 Turbo).
- **Memory**: ChromaDB (Vector Search for context retrieval).
- **Client**: Minimalist CLI (`test_interview.py`) for voice interaction.

## Prerequisites

- **OS**: Linux (Optimized for X11/Wayland)
- **Audio**: Microphone input.
- **API Key**: Groq API Key (Set in `.env`).

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd AI-Interview
   ```

2. **Create a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install System Dependencies**:
   (Required for `sounddevice` and `pyaudio`)
   ```bash
   sudo apt install libasound2-dev portaudio19-dev python3-dev
   # For screenshots on Wayland text fallback
   sudo apt install gnome-screenshot 
   ```

4. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Environment**:
   Create a `.env` file in the root directory:
   ```bash
   GROQ_API_KEY=gsk_...
   ```

## Usage

### 1. Start the Server (The "Brain")
The server handles all processing, capture, and agent logic.
```bash
uvicorn app.main:app --reload
```
*   **Audio Capture** starts immediately (Always-On).
*   **Screen Capture** waits for a session to start.

### 2. Start the Client (The "Candidate Interface")
The client is a thin CLI that displays the AI's questions and your transcriptions.
```bash
python3 test_interview.py
```
*   This triggers `/session/start`, enabling **Screen Capture**.
*   Speak clearly into your microphone.
*   Type `exit` to stop the session and generate feedback.

## Project Structure

- `app/main.py`: Entry point & Lifespan manager.
- `app/core/manager.py`: Central `SessionManager` that orchestrates Threads, State, and IO.
- `app/agents/graph.py`: LangGraph definition (Nodes: `generate_question`, `evaluate_answer`, etc.).
- `app/services/`:
    - `capture_service.py`: Threaded Audio/Screen capture (MSS/Gnome-Screenshot/SoundDevice).
    - `processing_service.py`: OCR, STT (Groq), and Summarization logic.
- `app/api/routes.py`: FastAPI endpoints.

## Observability

- **`stt.md`**: Live log of all transcribed audio.
- **`summary.md`**: Live log of visual summaries and agenda contexts extracted from the screen.
