from fastapi import APIRouter

router = APIRouter(
    prefix="/ai",
    tags=["AI Processing"]
)


@router.get("/status")
def ai_status():
    return {
        "status": "ready",
        "message": "AI processing API is available"
    }