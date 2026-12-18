from uuid import uuid4

from fastapi import APIRouter
from pydantic import BaseModel

from backend.core.settings import TTS_OUTPUT_DIR
from backend.services.inference_service import generate_speech

router = APIRouter()


class TTSRequest(BaseModel):
    text: str
    # One reference clip, or a list — multiple refs give a more stable clone.
    speaker_wav: str | list[str] | None = None
    language: str = "en"


@router.post("/tts")
def tts(req: TTSRequest):
    # Unique name per request: a fixed output.wav let concurrent calls
    # overwrite each other's audio.
    output_path = str(TTS_OUTPUT_DIR / f"tts_{uuid4().hex}.wav")

    result_path = generate_speech(
        text=req.text,
        output_path=output_path,
        speaker_wav=req.speaker_wav,
        language=req.language,
    )

    return {
        "status": "success",
        "output": result_path,
    }

