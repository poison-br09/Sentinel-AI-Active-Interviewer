import sounddevice as sd
import numpy as np
import time

def list_devices():
    print("\n=== Audio Devices ===")
    print(sd.query_devices())
    print(f"\nDefault Input Device: {sd.default.device[0]}")

def test_capture():
    duration = 5  # seconds
    fs = 16000
    print(f"\nrecording {duration} seconds...")
    myrecording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    print("finished recording.")
    
    # Analyze
    rms = np.sqrt(np.mean(myrecording**2))
    peak = np.max(np.abs(myrecording))
    print(f"RMS: {rms:.6f}")
    print(f"Peak: {peak:.6f}")
    
    if rms < 0.001:
        print("RESULT: SILENCE DETECTED (RMS < 0.001). Check Microphone.")
    else:
        print("RESULT: Audio signal detected.")

if __name__ == "__main__":
    try:
        list_devices()
        test_capture()
    except Exception as e:
        print(f"Error: {e}")
