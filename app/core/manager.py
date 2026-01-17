import asyncio
import logging
import time
from typing import Dict, Any, Literal
from app.services.processing_service import process_visual_frame, process_audio_chunk
from app.services.capture_service import ScreenCaptureManager, AudioCaptureManager
from app.core.vector_store import vector_store

from app.agents.graph import InterviewState, app as interview_agent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SessionManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SessionManager, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        """
        One-time initialization of resources (Always-On Mode).
        """
        logger.info("Initializing SessionManager...")
        
        # Use Global Vector Store Instance (Dependency Injection substitute)
        self.vector_store = vector_store
        
        # Initialize Capture Managers
        self.screen_capture = ScreenCaptureManager(callback=self.handle_observation)
        self.audio_capture = AudioCaptureManager(callback=self.handle_observation)
        
        # Initialize Default State (Empty)
        self.current_state = {
            "messages": [],
            "current_topic": "Project Presentation",
            "context_docs": [],
            "feedback": "",
            "next_action": "start",
            "scores": []
        }
        self.user_answer_buffer = []

        # Clear logs
        with open("stt.md", "w") as f: f.write("# Sentinel Audio Transcriptions\n\n")
        with open("summary.md", "w") as f: f.write("# Sentinel Visual Summaries\n\n")
        
        # Start Audio Thread Immediately (Always-On)
        self.is_running = True 
        self.audio_capture.start()
        self.is_capturing = True
        logger.info("Audio STT started (Always-On). Screen Capture waiting for session start.")

    def shutdown(self):
        """
        Called when application shuts down.
        """
        logger.info("Shutting down SessionManager...")
        self.is_running = False
        self.is_capturing = False
        self.screen_capture.stop()
        self.audio_capture.stop()

    def _log_to_file(self, data: Dict[str, Any]):
        """Append observation to local files for debugging."""
        try:
            timestamp = time.strftime("%H:%M:%S", time.localtime(data.get("timestamp", time.time())))
            ctype = data.get("content_type", "unknown")
            text = data.get("text", "")
            
            # STT -> stt.md
            if ctype == "audio":
                log_entry = f"**[{timestamp}]** {text}\n\n"
                with open("stt.md", "a") as f:
                    f.write(log_entry)
            
            # Summaries/Context -> summary.md
            elif ctype in ["agenda_context", "visual_summary"]:
                log_entry = f"### [{timestamp}] {ctype.replace('_', ' ').title()}\n{text}\n\n---\n"
                with open("summary.md", "a") as f:
                    f.write(log_entry)
                    
        except Exception as e:
            logger.error(f"Failed to write to local log: {e}")

    def handle_observation(self, data: Dict[str, Any]):
        """
        Callback for capture services.
        data: {timestamp, content_type, text, summary, mode_switch, duplicate, ...}
        """
        try:
            if data.get("duplicate"):
                return

            # Check for Mode Switch Signal (Fast -> Slow)
            if data.get("mode_switch") == "slow":
                from app.core.config import settings
                if self.screen_capture.interval != settings.SCREEN_CAPTURE_INTERVAL_SLOW:
                    self.screen_capture.set_interval(settings.SCREEN_CAPTURE_INTERVAL_SLOW)
            
            # Store the Primary Observation (Raw Text or Audio)
            # content_type is usually 'visual' or 'audio' here, unless specialized
            self.vector_store.add_observation(data)
            self._log_to_file(data) # <--- Log Raw/Audio
            
            # If Audio (STT), buffer it as potential user answer
            if data.get("content_type") == "audio" and data.get("text"):
                self.user_answer_buffer.append(data.get("text"))
            
            # If a Summary is generated (Agenda Context or Periodic Summary)
            # We store it as a distinct high-value observation
            if data.get("summary"):
                summary_data = data.copy()
                # Determine type: if it was agenda_context, keep it. Else visual_summary.
                if data.get("content_type") == "agenda_context":
                    summary_data["content_type"] = "agenda_context"
                else:
                    summary_data["content_type"] = "visual_summary"
                
                summary_data["text"] = data["summary"]
                self.vector_store.add_observation(summary_data)
                self._log_to_file(summary_data) # <--- Log Summary
                
        except Exception as e:
            logger.error(f"Error storing observation: {e}")

    def start_session(self):
        """
        Resets the Interview State for a new candidate.
        Starts Screen Capture for this session.
        """
        logger.info("Starting Interview Session...")
        
        # Start Screen Capture (Session-Specific)
        try:
            self.screen_capture.start()
            logger.info("Screen Capture Started.")
        except RuntimeError:
            # If thread already started, we might need a way to reset it, or just ignore.
            # But normally we stop it in stop_session.
            pass
        except Exception as e:
            logger.error(f"Failed to start screen capture: {e}")

        self.current_state = InterviewState(
            messages=[], 
            context=[], 
            question_count=0, 
            scores={
                "technical_depth": 0,
                "clarity": 0,
                "originality": 0,
                "implementation": 0
            }
        )
        self.user_answer_buffer = [] 
        return {"status": "Session started"}

    def stop_session(self):
        """
        Marks the interview as paused/stopped in state.
        Stops Screen Capture.
        """
        logger.info("Stopping Interview Session...")
        
        # Stop Screen Capture
        try:
            self.screen_capture.stop()
            logger.info("Screen Capture Stopped.")
        except Exception as e:
            logger.error(f"Failed to stop screen capture: {e}")

        return {"status": "Session stopped"}

    async def advance_interview_step(self, user_input: str = None):
        """
        Main loop step: Invoke LangGraph agent.
        """
        if not self.is_running:
            return {"status": "error", "details": "Session not started. Please call /session/start first."}

        try:
            # Determine User Input (Priority: API Argument > STT Buffer)
            final_input = None
            if user_input:
                final_input = user_input
            elif self.user_answer_buffer:
                # Concatenate buffered speech
                final_input = " ".join(self.user_answer_buffer)
                self.user_answer_buffer = [] # Clear buffer
            
            # If this is NOT the first turn (history exists) AND we have no input
            # We should probably wait, UNLESS we are just starting.
            history = self.current_state.get("messages", [])
            is_first_turn = len(history) == 0
            
            if not is_first_turn and not final_input:
                # If we are waiting for an answer, return status WITHOUT logging "Advancing..."
                return {
                    "assistant_message": None,
                    "status": "listening",
                    "details": "Waiting for user input..."
                }

            logger.info(f"Advancing interview step... (Input: {bool(final_input)})")
            
            # Update state with user input
            if final_input:
                self.current_state["messages"].append({"role": "user", "content": final_input})
            
            # Invoke the graph
            new_state = interview_agent.invoke(self.current_state)
            self.current_state = new_state
            
            # Extract last message
            messages = self.current_state.get("messages", [])
            last_message = ""
            if messages and messages[-1]["role"] == "assistant":
                last_message = messages[-1]["content"]
            
            feedback = self.current_state.get("feedback", "")
            
            return {
                "assistant_message": last_message,
                "feedback": feedback,
                "status": "success"
            }
        except Exception as e:
            logger.error(f"Error in interview agent: {e}")
            return {
                "assistant_message": "Sorry, I encountered an error.",
                "status": "error",
                "details": str(e)
            }

session_manager = SessionManager()
