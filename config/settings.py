import os
from dotenv import load_dotenv

load_dotenv()

# Google Credentials Config
GOOGLE_CREDENTIALS_FILE = os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json")
SHEETS_NAME = os.getenv("SHEETS_NAME", "HDFC_Customer_Queries")

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")