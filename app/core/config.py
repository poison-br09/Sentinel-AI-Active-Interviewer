from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GROQ_API_KEY: str = ""
    LLM_MODEL: str = "llama-3.3-70b-versatile"
    
    # Capture Settings
    SCREEN_CAPTURE_INTERVAL_FAST: int = 1  # Initial scan
    SCREEN_CAPTURE_INTERVAL_SLOW: int = 5  # After agenda detection
    AUDIO_CAPTURE_CHUNK: int = 5  # seconds (reduced for faster testing)
    
    # Processing Settings
    SCREEN_DELTA_THRESHOLD: float = 0.05  # 5% difference
    
    # Vector DB
    CHROMA_DB_PATH: str = "./data/chroma_db"

    # Point to .env in the project root
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore" # Ignore extra fields in .env
    )

settings = Settings()
