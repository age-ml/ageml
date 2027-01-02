"""Default of every setting, in one place. A specification, `.env`, an environment variable or a
command-line option replaces them; `ageml settings` shows what is in effect.

Durations are in seconds here; everywhere else they also accept units, such as `30m`.
"""

from typing import Final

# evaluation (the metric defaults to that of the task, in `components.tasks`)
SPLIT_SEED = 0
TEST_FRACTION = 0.2
FOLDS = 1  # a holdout of VALIDATION_FRACTION
VALIDATION_FRACTION = 0.25

# budget
TRIALS = 20
FITS = None  # unlimited
MAX_TIME = None  # unlimited
PLANS = None  # as many as the trials can try
MAX_PLANNING_TIME = 10.0
LLM_REQUESTS = 50

# seeds
PLANNING_SEED = 0
SEARCH_SEED = 0
ESTIMATOR_SEEDS = (0,)
FINAL_SEED = None  # the first estimator seed
REPEATS = 1

# search
SEARCH_STRATEGY: Final = "grid"
SEARCH_BATCH = 4
TURNS = None  # equal, unless the strategy is guided
PRIORITIZER: Final = "llm"  # if there is one; otherwise plans take turns in their seeded order
SHORTLIST = None  # as many plans as EXPLORATION leaves
EXPLORATION = 0.25
STOP_AFTER = None  # never, unless the strategy is guided
GUIDED_STOP_AFTER = 5  # a third less to compute, and the same winners, in the benchmarks

# execution
WORKERS = 1
THREADS = 1
MAX_FIT_TIME = 300.0
FIT_ATTEMPTS = 2

# generation
SOURCE: Final = "template"
REPAIRS = 2
APPROVAL: Final = "person"  # who admits components that a model wrote
JUDGE = None  # the model of `llm` also judges what was written

# assistance: what a language model helps with, when one can be reached
ASSISTANCE: Final = "auto"  # turned off by itself if the endpoint is unreachable at the start
ASSIST_COLUMNS = True
ASSIST_VALUES: Final = "public"  # only of columns that raise no privacy concern
ASSIST_RANGES = True
ASSIST_RULES = True

# llm
LLM_PROVIDER: Final = "ollama"
LLM_MODEL = "gemma4:31b"
LLM_BASE_URL = "http://localhost:11434"  # for ollama; others have their own
LLM_TEMPERATURE = 0.0
LLM_THINKING = False  # for ollama; reasoning first takes minutes instead of seconds
LLM_MAX_OUTPUT_TOKENS = 8192
LLM_TIMEOUT = 300.0
LLM_ATTEMPTS = 2
LLM_RETRY_DELAY = 1.0
LLM_MAX_INFLIGHT = 1

# this machine; never part of a specification
IMAGE = None  # run fits as local processes
NOMAD = None  # how many containers to keep on a Nomad cluster, for the fits of a run
NOMAD_IMAGE = None  # the official Python image, of the version in use here
NOMAD_MEMORY = 4096  # MiB for each fit
ALLOW_LIBRARIES = ()  # besides scikit-learn and imbalanced-learn, whose classes may be named
HOME = "~/.ageml"  # holds runs/ and the local MLflow store: mlflow.db and mlruns/
RUNS_DIR = None  # `runs` in HOME
TRACK = None  # yes if MLflow is installed
MLFLOW_URI = None  # MLFLOW_TRACKING_URI if set, otherwise the store in HOME
MLFLOW_EXPERIMENT = None  # the name in the specification, otherwise the name of the data file
