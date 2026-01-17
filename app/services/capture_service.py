import threading
import time
import mss
import numpy as np
import sounddevice as sd
import queue
import asyncio
import sys
import logging
from typing import Callable, Any
from app.core.config import settings
from app.services.processing_service import process_visual_frame, process_audio_chunk

logger = logging.getLogger(__name__)

class ScreenCaptureManager:
    def __init__(self, callback: Callable[[dict], None]):
        self.interval = settings.SCREEN_CAPTURE_INTERVAL_FAST
        self.stop_event = threading.Event()
        self.callback = callback
        self.last_frame = None
        self.thread = None

    def set_interval(self, new_interval: int):
        logger.info(f"Switching capture interval to {new_interval}s")
        self.interval = new_interval

    def start(self):
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def _capture_loop(self):
        with mss.mss() as sct:
            # Monitor selection can be tricky cross-platform. 
            # On Linux/Windows sct.monitors[1] is usually primary.
            # We'll try to stick to that, but handle index errors.
            monitor_idx = 1
            if len(sct.monitors) < 2:
                monitor_idx = 0
            
            monitor = sct.monitors[monitor_idx]
            
            while not self.stop_event.is_set():
                start_time = time.time()
                frame = None
                
                try:
                    # Method A: Try MSS (Fast, Cross-platform, X11)
                    sct_img = sct.grab(monitor)
                    frame = np.array(sct_img)
                    # MSS returns BGRA, we need BGR
                    frame = frame[:, :, :3]
                
                except (mss.exception.ScreenShotError, OSError) as e:
                    # Method B: Fallback for Linux Wayland (gnome-screenshot)
                    if sys.platform.startswith("linux"):
                        frame = self._linux_wayland_fallback()
                        if frame is None:
                             logger.error(f"Capture failed (MSS & Fallback): {e}")
                    else:
                        logger.error(f"Capture failed: {e}")

                if frame is not None:
                    try:
                        # Async process
                        result = asyncio.run(process_visual_frame(frame, self.last_frame))
                        
                        if result:
                            self.last_frame = result["processed_frame"]
                            output = result.copy()
                            del output["processed_frame"]
                            self.callback(output)
                    except Exception as e:
                        logger.error(f"Error in processing frame: {e}")

                # Sleep needed duration
                elapsed = time.time() - start_time
                sleep_time = max(0, self.interval - elapsed)
                time.sleep(sleep_time)

    def _linux_wayland_fallback(self):
        """
        Fallback for Wayland where MSS (XGetImage) fails.
        Uses gnome-screenshot with a temporary file.
        """
        import subprocess
        import cv2
        import tempfile
        import os
        
        temp_filename = None
        try:
            # Create temp file
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                temp_filename = tf.name

            # Capture to file
            process = subprocess.Popen(
                ["gnome-screenshot", "-p", "-f", temp_filename],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
            )
            _, stderr = process.communicate()
            
            if process.returncode != 0:
                return None
                
            # Read image
            frame = cv2.imread(temp_filename)
            return frame
            
        except Exception as e:
            logger.error(f"Fallback Error: {e}")
            return None
        finally:
            # Cleanup
            if temp_filename and os.path.exists(temp_filename):
                try:
                    os.remove(temp_filename)
                except:
                    pass

class AudioCaptureManager:
    def __init__(self, callback: Callable[[dict], None]):
        self.chunk_duration = settings.AUDIO_CAPTURE_CHUNK
        self.sample_rate = 16000 # Standard for Whisper
        self.channels = 1
        self.callback = callback
        self.stop_event = threading.Event()
        self.thread = None
        self.queue = queue.Queue()

    def start(self):
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        logger.info(f"Audio Capture Started. Device: {sd.default.device}, SR: {self.sample_rate}")

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"Audio status: {status}")
        self.queue.put(indata.copy())

    def _capture_loop(self):
        # We need to collect chunks of 'chunk_duration' seconds.
        # sounddevice callback gives small blocks. We need to aggregate.
        
        frames_per_chunk = int(self.sample_rate * self.chunk_duration)
        buffer = []
        current_frames = 0
        
        with sd.InputStream(samplerate=self.sample_rate, 
                            channels=self.channels, 
                            callback=self._audio_callback):
            while not self.stop_event.is_set():
                try:
                    data = self.queue.get(timeout=1) # 1 sec timeout to check stop_event
                    buffer.append(data)
                    current_frames += len(data)
                    
                    if current_frames >= frames_per_chunk:
                        # Process
                        full_chunk = np.concatenate(buffer)
                        # Trim to exact size if needed or just use it.
                        
                        # Async process
                        try:
                            result = asyncio.run(process_audio_chunk(full_chunk, self.sample_rate))
                            if result:
                                self.callback(result)
                        except Exception as e:
                            logger.error(f"Error processing audio: {e}")
                            
                        # Reset
                        buffer = []
                        current_frames = 0
                        
                except queue.Empty:
                    continue
