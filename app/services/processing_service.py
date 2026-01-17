import cv2
import numpy as np
import pytesseract
import time
from groq import AsyncGroq
import httpx
import base64
import io
import scipy.io.wavfile
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)

# Initialize Groq client
client = AsyncGroq(api_key=settings.GROQ_API_KEY)

async def summarize_text(text: str, content_type: str) -> str:
    """
    Summarize raw text using LLM to extract semantic meaning.
    """
    if not text or len(text) < 20: # Skip very short text
        return text

    try:
        if not settings.GROQ_API_KEY:
             return f"[Raw] {text}"

        system_prompt = f"""You are a concise summarizer for a Technical Interview Assistant.
Your goal is to extract the KEY SEMANTIC MEANING from the following {content_type} observation.
Keep it extremely brief (1-2 sentences). Focus on technical concepts, keywords, and code logic.
Ignore noise."""

        # Truncate text to avoid Rate Limit (TPM)
        # Groq Instant model has ~6k TPM limit. 3.3-70b has higher but still good to limit.
        # 12000 chars is roughly 3000-4000 tokens.
        truncated_text = text[:12000] 
        
        completion = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": truncated_text}
            ],
            temperature=0.3,
            max_tokens=200 # Increased for better summaries
        )
        return completion.choices[0].message.content
    except Exception as e:
        logger.error(f"Summarization Error: {e}")
        return text

# Buffer state
class TextBuffer:
    def __init__(self):
        self.buffer = []
        self.last_summary_time = time.time()
        self.last_text = ""
        self.mode = "fast" # 'fast' (Agenda seeking) or 'slow' (Periodic)

visual_buffer = TextBuffer()

async def process_visual_frame(frame_np: np.ndarray, last_frame_np: np.ndarray | None):
    """
    Process a visual frame:
    1. Delta Check.
    2. OCR.
    3. Agenda Detection (Immediate Context).
    4. Periodic Buffering (Periodic Summary).
    """
    timestamp = time.time()
    
    if frame_np is None:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(frame_np, cv2.COLOR_BGR2GRAY)
    
    # Delta Check
    if last_frame_np is not None:
        if gray.shape != last_frame_np.shape:
            pass
        else:
            diff = cv2.absdiff(gray, last_frame_np)
            non_zero_count = np.count_nonzero(diff)
            total_pixels = diff.size
            percentage_diff = non_zero_count / total_pixels
            
            if percentage_diff < settings.SCREEN_DELTA_THRESHOLD:
                return None

    # OCR
    try:
        text = pytesseract.image_to_string(gray)
        clean_text = text.strip()
        
        if not clean_text or len(clean_text) < 5:
            return None
            
        # Deduplication
        if clean_text == visual_buffer.last_text:
            return {"processed_frame": gray, "duplicate": True}

        visual_buffer.last_text = clean_text
        
        # Check for Agenda/Table of Contents keywords
        text_lower = clean_text.lower()
        agenda_keywords = ["agenda", "table of content", "overview", "contents", "roadmap"]
        is_agenda = any(kw in text_lower for kw in agenda_keywords) # Simple keyword check

        summary = None
        content_type = "visual" # Default raw

        # LOGIC BRANCHING
        
        # 1. Agenda Found (Fast Mode -> Switch to Slow)
        if is_agenda and visual_buffer.mode == "fast":
            logger.info("Agenda Detected! Extracting Context...")
            # Immediate extraction of the Agenda for Context
            summary = await summarize_text(clean_text, "Agenda/Table of Contents for the Interview")
            content_type = "agenda_context" # Special type
            visual_buffer.mode = "slow" # State switch handled here or in manager, better set here to avoid double trigger
            
        # 2. Regular Periodic Summarization
        else:
            visual_buffer.buffer.append(clean_text)
            
            # Check Summary Timer (30s)
            if time.time() - visual_buffer.last_summary_time > 30:
                if visual_buffer.buffer:
                    full_text = "\n".join(visual_buffer.buffer)
                    logger.info("Generating periodic summary (30s)...")
                    summary = await summarize_text(full_text, "screen activity history (last 30s)")
                    content_type = "visual_summary"
                    visual_buffer.buffer = [] 
                    visual_buffer.last_summary_time = time.time()

        return {
            "timestamp": timestamp,
            "content_type": content_type, # 'visual', 'agenda_context', or 'visual_summary'
            "text": clean_text, # Raw text always available
            "summary": summary, # Present for 'agenda_context' or 'visual_summary'
            "mode_switch": "slow" if (is_agenda and visual_buffer.mode == "fast") else None, # Signal to manager
            "processed_frame": gray
        }

    except Exception as e:
        logger.error(f"OCR Error: {e}")
        return None

async def process_audio_chunk(audio_data: np.ndarray, sample_rate: int):
    """
    Process audio chunk:
    1. Send to Groq Whisper API for STT.
    2. Summarize the transcript.
    """
    timestamp = time.time()
    
    # Check for silence
    # Check for silence
    rms = np.sqrt(np.mean(audio_data**2))
    if rms < 0.005: # Lowered threshold
        # logger.info(f"Silence detected (RMS: {rms:.4f})") 
        return None
    
    # Convert to WAV in-memory
    audio_int16 = (audio_data * 32767).astype(np.int16)
    buffer = io.BytesIO()
    scipy.io.wavfile.write(buffer, sample_rate, audio_int16)
    buffer.name = "audio.wav"
    buffer.seek(0)
    
    try:
        # Whisper API (STT)
        # Note: Groq Python client usually handles the file reading.
        # We might need to ensure 'client' here is the async client.
        if not settings.GROQ_API_KEY:
             return {
                "timestamp": timestamp,
                "content_type": "audio",
                "text": "[MOCK] Audio transcript"
            }

        logger.info(f"Sending audio to Groq ({len(buffer.getbuffer())} bytes)...")
        transcription = await client.audio.transcriptions.create(
            file=(buffer.name, buffer.read()),
            model="whisper-large-v3-turbo", # User requested Turbo model
            response_format="text"
        )
        logger.info("STT Success!")
        
        # Determine text content based on return type.
        # response_format="text" returns a str.
        raw_text = str(transcription).strip()
        
        if not raw_text:
            return None
            
        # Summarize
        summary = await summarize_text(raw_text, "speech transcript")
            
        return {
            "timestamp": timestamp,
            "content_type": "audio",
            "text": summary,
            "raw_text": raw_text
        }
    except Exception as e:
        logger.error(f"Audio Processing Error: {e}")
        return None
