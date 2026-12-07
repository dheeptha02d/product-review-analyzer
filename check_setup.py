import os
import sys

import groq
import pandas
import pydantic
import fastapi
import sklearn
import pytest

from dotenv import load_dotenv

load_dotenv()

print("Python:", sys.version)
print("Groq:", groq.__version__)
print("Pandas:", pandas.__version__)
print("Pydantic:", pydantic.__version__)
print("FastAPI:", fastapi.__version__)

if os.getenv("GROQ_API_KEY"):
    print("Groq API key: Configured")
else:
    print("Groq API key: Missing")

print("\nEnvironment setup successful!")