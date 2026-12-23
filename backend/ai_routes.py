import os
import requests
from dotenv import load_dotenv
from fastapi import APIRouter



from fastapi import UploadFile, File, HTTPException


load_dotenv()

router = APIRouter(
    prefix="/ai",
    tags=["AI Processing"]
)

COLAB_API_URL = os.getenv("COLAB_API_URL")


@router.get("/status")
def ai_status():
    return {
        "status": "ready",
        "message": "AI processing API is available"
    }


@router.get("/colab-status")
def colab_status():

    try:
        response = requests.get(
            f"{COLAB_API_URL}/health",
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:
        return {
            "status": "error",
            "message": str(e)
        }

    # ==============================
# TRANSREID API
# ==============================

@router.post("/reid")
async def transreid_processing(file: UploadFile = File(...)):

    try:
        image_data = await file.read()

        response = requests.post(
            f"{COLAB_API_URL}/reid",
            files={
                "file": (
                    file.filename or "person.jpg",
                    image_data,
                    file.content_type or "image/jpeg"
                )
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )