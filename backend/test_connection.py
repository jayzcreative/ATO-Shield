from src.db.supabase_client import get_supabase

supabase = get_supabase()
response = supabase.table("model_versions").select("*").execute()
print("Connection successful. Rows found:", len(response.data))