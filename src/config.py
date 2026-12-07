
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Read Groq API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing!")

# Model configuration
MODEL_A = "openai/gpt-oss-20b"
MODEL_B = "openai/gpt-oss-120b"
# Generation settings
TEMPERATURE = 0.2
MAX_COMPLETION_TOKENS = 500

# Retry configuration
MAX_RETRIES = 3
