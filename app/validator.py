import io
import logging
import re
from functools import lru_cache

import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

from app.config import PASS_ANSWER, VQA_MODEL_ID
from app.schemas import CriterionResult, ValidationResponse

logger = logging.getLogger("image_validation")


@lru_cache(maxsize=1)
def _load_model() -> tuple:
    """Load BLIP VQA model once and cache it for the process lifetime."""
    logger.info("Loading BLIP VQA model: %s (downloads ~1.5 GB on first run)", VQA_MODEL_ID)
    processor = BlipProcessor.from_pretrained(VQA_MODEL_ID)
    model = BlipForQuestionAnswering.from_pretrained(VQA_MODEL_ID)
    model.eval()
    logger.info("BLIP VQA model loaded successfully")
    return model, processor


def _criterion_to_question(criterion: str) -> str:
    """
    Wrap a validation criterion as a direct yes/no question for BLIP.

    BLIP answers questions about images best when phrased as a question.
    We frame it as: "Is it true that [criterion]?"
    """
    criterion = criterion.strip().rstrip(".,;")
    # If it's already a question, use it as-is
    if criterion.endswith("?"):
        return criterion
    return f"Is it true that {criterion}?"


def parse_criteria(instructions: str) -> list[str]:
    """
    Split free-form validation instructions into individual, testable criteria.

    Handles:
      - Newline-separated lists
      - Semicolon-separated clauses
      - Numbered/bulleted lists  (1. / 1) / - / *)
      - Comma-and-joined phrases
    """
    segments = re.split(r"[\n;]", instructions)
    criteria: list[str] = []

    for seg in segments:
        seg = re.sub(r"^\s*(\d+[\.\)]|[-*])\s*", "", seg).strip()
        parts = re.split(r",\s+and\s+", seg, flags=re.IGNORECASE)
        for part in parts:
            part = part.strip().rstrip(".,")
            if len(part) > 6:
                criteria.append(part)

    return criteria


def _ask(image: Image.Image, question: str, model, processor) -> str:
    """Run a single VQA inference and return the answer string."""
    inputs = processor(images=image, text=question, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(**inputs)
    answer = processor.decode(output_ids[0], skip_special_tokens=True).strip().lower()
    return answer


async def validate_image(
    image_bytes: bytes, media_type: str, instructions: str
) -> ValidationResponse:
    criteria = parse_criteria(instructions)
    if not criteria:
        criteria = [instructions.strip()]

    model, processor = _load_model()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    logger.info(
        "Validating image (%d bytes) against %d criteria via BLIP VQA",
        len(image_bytes),
        len(criteria),
    )

    breakdown: list[CriterionResult] = []
    for criterion in criteria:
        question = _criterion_to_question(criterion)
        answer = _ask(image, question, model, processor)
        passed = answer.startswith(PASS_ANSWER)

        logger.debug(
            "  [%s] Q: %r  →  A: %r",
            "PASS" if passed else "FAIL",
            question,
            answer,
        )

        breakdown.append(
            CriterionResult(
                requirement=criterion,
                status="pass" if passed else "fail",
                feedback=f'Model answered "{answer}" to: {question}',
            )
        )

    overall_pass = all(r.status == "pass" for r in breakdown)
    return ValidationResponse(overall_pass=overall_pass, criteria_breakdown=breakdown)
