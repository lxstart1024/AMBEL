"""Paths, model selection, and request options for AMBEL."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "dataset"  # Contains benign/ and malware/.
OUTPUT_ROOT = ROOT / "output"
MODEL_REGISTRY = ROOT / "models.json"

STATIC_DIRS = ("result_s",)
SCENARIOS = (
    "FULL_O3", "REP_DEC_O3", "REP_DALVIK_O3", "NO_RUNTIME_O3",
    "NO_NETWORK_O3", "FULL_O1", "FULL_O2",
)
SELECTED_MODELS = ("gpt", "claude", "gemini", "deepseek", "qwen")

ACTION = "plan"  # plan, work, collect, status, retry
LEVEL = "all"  # all, bcu, application
EXECUTE_API = False
MAX_OUTPUT_TOKENS = 32_768
APP_INPUT_TOKEN_BUDGET = 100_000
TOKEN_SAFETY_FACTOR = 1.0

API_TIMEOUT_SECONDS = 300
POLL_SECONDS = 60
MAX_WORK_CYCLES = 1440
BATCH_MAX_REQUESTS = 40
BATCH_MAX_BYTES = 15_000_000
BATCH_MAX_INPUT_TOKENS = 1_000_000
MAX_NEW_TASKS_PER_MODEL_PER_CYCLE = 50
MAX_ATTEMPTS = 3

# Use only after verifying an interrupted submission with the provider.
RECONCILE_JOB_ID = ""
RECONCILE_REMOTE_ID = ""
CONFIRM_NO_REMOTE_JOB = False
RELEASE_UNKNOWN_SYNC_TASKS = ()
