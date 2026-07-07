from supabase import create_client, Client
from src.config import SUPABASE_URL, SUPABASE_SERVICE_KEY

_client: Client | None = None

def get_supabase() -> Client:
    """Returns a singleton Supabase client using the service role key.
    This bypasses RLS — intended for backend/ML use only, never expose to frontend."""
    global _client
    if _client is None:
        _client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    return _client