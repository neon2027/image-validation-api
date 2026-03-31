VQA_MODEL_ID = "Salesforce/blip-vqa-base"
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_FILE_SIZE_MB = 20

# BLIP VQA returns tokens like "yes", "no", "maybe".
# Any answer starting with "yes" counts as a pass.
PASS_ANSWER = "yes"
