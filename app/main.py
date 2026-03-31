import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.config import ALLOWED_MIME_TYPES, MAX_FILE_SIZE_MB
from app.schemas import ValidationResponse
from app.validator import validate_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("image_validation")

app = FastAPI(
    title="Image Validation API",
    description="Validate images against natural-language criteria using CLIP (local, no API cost).",
    version="1.0.0",
)


@app.post("/validate", response_model=ValidationResponse)
async def validate(
    image: UploadFile = File(..., description="Image file (JPEG, PNG, GIF, WebP)"),
    instructions: str = Form(
        ..., description="Natural-language validation criteria"
    ),
):
    # --- file type check ---
    if image.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{image.content_type}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_MIME_TYPES))}",
        )

    # --- read & size check ---
    image_bytes = await image.read()
    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_FILE_SIZE_MB} MB limit.",
        )

    if not instructions.strip():
        raise HTTPException(
            status_code=422,
            detail="Validation instructions must not be empty.",
        )

    logger.info(
        "Received validation request: file=%s (%s, %d bytes), instructions=%r",
        image.filename,
        image.content_type,
        len(image_bytes),
        instructions[:120],
    )

    try:
        result = await validate_image(image_bytes, image.content_type, instructions)
    except Exception:
        logger.exception("Claude API call failed")
        raise HTTPException(
            status_code=502,
            detail="Image validation service is temporarily unavailable.",
        )

    return result
