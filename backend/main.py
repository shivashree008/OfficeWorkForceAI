
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.ai_routes import router as ai_router
app = FastAPI(
    title="Office Workforce Intelligence API",
    description="Workforce Management and AI Activity Analytics",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
def home():
    return {
        "message": "Office Workforce API is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

app.include_router(ai_router)