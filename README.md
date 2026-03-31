# Image Validation API

A production-ready FastAPI application that validates images against natural-language criteria using **BLIP VQA** (Visual Question Answering) — fully local, no API keys, no billing.

## How It Works

Each validation criterion is converted into a yes/no question and answered by the BLIP VQA model (`Salesforce/blip-vqa-base`, ~1.5 GB). This approach handles negation and fine-grained visual details correctly — something embedding-similarity models like CLIP cannot reliably do.

## Requirements

- Python 3.9+
- ~1.5 GB disk space (model download, one-time)
- CPU is sufficient; GPU optional for faster inference

## Setup

```bash
git clone https://github.com/<your-username>/image-validation-api.git
cd image-validation-api

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

No API keys or environment variables are required.

## Running the Server

```bash
uvicorn app.main:app --reload
```

The server starts at `http://127.0.0.1:8000`. The BLIP model is downloaded automatically on first request and cached locally by Hugging Face.

Interactive API docs: `http://127.0.0.1:8000/docs`

## API Reference

### `POST /validate`

Validates an image against a set of natural-language criteria.

**Request** — multipart form data:

| Field | Type | Description |
|-------|------|-------------|
| `image` | file | Image to validate (JPEG, PNG, GIF, WebP, max 20 MB) |
| `instructions` | string | Validation criteria in plain English |

**Response** — JSON:

```json
{
  "overall_pass": false,
  "criteria_breakdown": [
    {
      "requirement": "The dog must not have its tongue out",
      "status": "fail",
      "feedback": "Model answered \"no\" to: Is it true that The dog must not have its tongue out?"
    },
    {
      "requirement": "the subject must be wearing formal attire",
      "status": "pass",
      "feedback": "Model answered \"yes\" to: Is it true that the subject must be wearing formal attire?"
    }
  ]
}
```

`overall_pass` is `true` only when **every** criterion passes.

## Writing Effective Instructions

For best accuracy, write criteria as explicit, atomic statements:

| Less effective | More effective |
|----------------|---------------|
| "looks professional" | "the subject is wearing a suit or formal shirt" |
| "clean background" | "the background is plain white with no objects" |
| "good framing" | "the subject's face and shoulders fill at least 70% of the frame" |
| "no distractions" | "there is no visible text, watermark, or logo in the image" |

**Tips:**

- One condition per criterion — separate with newlines or semicolons.
- Use "must not" / "must have" phrasing for clear pass/fail evaluation.
- Avoid subjective or emotional descriptors ("happy", "nice", "clean-looking").
- Describe what is visible, not what you feel about it.

**Example instructions string:**

```
The subject must be looking directly at the camera
The background must be solid white
The subject must not be wearing sunglasses
The framing must show the head and shoulders only
```

## Supported File Types

`image/jpeg`, `image/png`, `image/gif`, `image/webp`

## Project Structure

```
image-validation-api/
├── app/
│   ├── config.py      # Model ID and settings
│   ├── schemas.py     # Pydantic response models
│   ├── validator.py   # BLIP VQA inference logic
│   └── main.py        # FastAPI app and /validate endpoint
├── requirements.txt
├── .env.example
└── .gitignore
```
