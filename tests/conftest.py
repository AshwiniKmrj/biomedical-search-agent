"""Settings for the whole test run."""

import os

# tests never send traces to LangSmith, even when .env turns tracing on (load_dotenv keeps variables already set)
os.environ["LANGSMITH_TRACING"] = "false"
