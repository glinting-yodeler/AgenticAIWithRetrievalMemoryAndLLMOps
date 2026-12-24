"""
utils/client.py
Shared Databricks + MLflow client utilities for PA-1.
"""
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN")
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST")
DATABRICKS_ENDPOINT = (
    os.getenv("DATABRICKS_MODEL_ENDPOINT")
    or os.getenv("MODEL_ENDPOINT_NAME")
    or os.getenv("DATABRICKS_MODEL")
)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI")
# Define common context limits for token budgeting
CONTEXT_LIMITS = {
    "databricks-meta-llama-3-3-70b-instruct": 128000,
    "databricks-meta-llama-3-1-8b-instruct": 128000,
    "databricks-meta-llama-3-1-70b-instruct": 128000,
    "databricks-llama-4-maverick": 128000,
    "databricks-gemma-3-12b": 128000,
    "databricks-qwen35-122b-a10b": 128000,
    "databricks-claude-3-7-sonnet": 200000,
    "databricks-claude-sonnet-4": 200000,
    "default": 128000,
}

def get_openai_client() -> OpenAI:
    """
    Initializes and returns an OpenAI client configured for Databricks Model Serving.
    """
    return OpenAI(
        api_key=DATABRICKS_TOKEN,
        base_url=f"{DATABRICKS_HOST.rstrip('/')}/serving-endpoints",
    )

