from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router as api_router
from app.core.logger import setup_logger

setup_logger()

from contextlib import asynccontextmanager
from app.core.manager import session_manager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Start Capture Threads
    session_manager.initialize()
    yield
    # Shutdown: Stop Capture Threads
    session_manager.shutdown()

app = FastAPI(title="Sentinel: AI Active Interviewer", lifespan=lifespan)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routes
app.include_router(api_router)

@app.get("/")
def read_root():
    return {"message": "Sentinel AI is ready."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
