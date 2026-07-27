"""Application-wide constants.

No magic numbers anywhere else — reference this module.
"""

from pathlib import Path

# --- Pipeline ---
MAX_LLM_CALLS_PER_TURN: int = 2
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_SEED: int = 42

# --- LLM runtime ---
# Keep the model resident between turns so each call doesn't pay the cold-load
# cost (the single biggest source of per-turn latency on a local model).
LLM_KEEP_ALIVE: str = "30m"
# Cap generated tokens — plans and summaries are short, so this stops the model
# from running on and bounds worst-case latency.
LLM_NUM_PREDICT: int = 900

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = BASE_DIR / "datasets"
CACHE_DIR = BASE_DIR / ".cache"

# --- Data ---
MAX_ROWS_DEFAULT: int = 2_000_000
MAX_ROWS = MAX_ROWS_DEFAULT
MEMORY_LIMIT_GB_DEFAULT: int = 4

# MAX_ROWS caps what may be read *in*. These cap what may travel *out* of the
# Executor. A plan whose last step is a filter ("remove the outliers") leaves
# ~1M rows in hand; carrying them into ExecutionResult.data means a 271 MB API
# response, and formatting them for the Summarizer means an 81M-token prompt
# against a 128k window. Aggregated answers are far below these caps; only raw
# row dumps hit them, and they are truncated with a recorded DroppedRef.
MAX_RESULT_ROWS: int = 50_000
# The Summarizer needs a representative taste of the rows, never all of them:
# the charts already carry the values, and the Guard checks against this view.
MAX_SUMMARY_SAMPLE_ROWS: int = 100
SUPPORTED_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {".csv", ".xlsx", ".xls", ".json", ".ndjson", ".jsonl", ".parquet", ".tsv", ".txt"}
)
MAX_UPLOAD_SIZE_MB: int = 500

# --- Conversation ---
CONTEXT_WINDOW_TURNS: int = 10
MAX_MESSAGE_LENGTH: int = 10_000

# --- Chart ---
MIN_ROWS_FOR_CHART: int = 2
MAX_SERIES_PER_CHART: int = 20
DEFAULT_CHART_WIDTH: int = 800
DEFAULT_CHART_HEIGHT: int = 400
OUTLIER_MIN: int = 0
R_MIN: float = 0.5
P_MAX: float = 0.05
DONUT_MAX: int = 6
BAR_MAX: int = 25
TOP_N_LIMIT: int = 15

# --- Cache ---
CACHE_SIZE_LIMIT_GB: int = 2
CACHE_EVICTION_POLICY: str = "least-recently-used"
CACHE_TTL_SECONDS: int = 3600

# --- Server ---
BACKEND_HOST: str = "0.0.0.0"
BACKEND_PORT: int = 8000
FRONTEND_PORT: int = 5173
CORS_ORIGIN: str = "http://localhost:5173"

# --- Profiler ---
CARDINALITY_THRESHOLD_CATEGORICAL: int = 50
NULL_RATIO_THRESHOLD_DROP: float = 0.95

# Semantic type inference.
# These are absolute counts and shape tests, never ratios of the row count:
# a cardinality *ratio* threshold shrinks as a dataset grows, so the same
# column changes type purely because more rows arrived (see PolarsProfiler).
IDENTIFIER_MIN_CARDINALITY_RATIO: float = 0.9
FREE_TEXT_MIN_AVG_LENGTH: int = 50
# An integer column with no more distinct values than this reads as a code or
# flag (status, is_active, quarter) rather than a measure.
NUMERIC_CODE_MAX_DISTINCT: int = 12
