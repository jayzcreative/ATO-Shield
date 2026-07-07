import os
from dotenv import load_dotenv
from pathlib import Path

# Load .env from the backend root, regardless of where this is run from
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
    raise ValueError(
        "Missing SUPABASE_URL or SUPABASE_SERVICE_KEY. Check your .env file."
    )

# Data paths
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_SNAPSHOTS_DIR = BASE_DIR / "data" / "snapshots"
MODELS_DIR = BASE_DIR / "src" / "models"

# Tiering thresholds (tune later based on evaluation)
AUTO_CLEAR_THRESHOLD = 0.3   # below this score -> auto-clear
HARD_BLOCK_THRESHOLD = 0.8   # above this score -> hard block
# anything in between -> step-up auth