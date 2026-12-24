"""Values shared by two or more modules."""

from enum import StrEnum, auto

# Average year length including leap years.
DAYS_PER_YEAR = 365.25

MIN_PRICES_FOR_RETURN = 2
MIN_PRICES_FOR_VOLATILITY = 3

HUMAN_NODE = "human"
SUPERVISOR_NODE = "supervisor"
SUMMARIZE_NODE = "summarize"
ANALYSIS_AGENT_NODE = "analysis_agent"
RULES_AGENT_NODE = "rules_agent"
GENERAL_AGENT_NODE = "general_agent"
OUT_OF_SCOPE_NODE = "out_of_scope"

# Nodes inside every agent subgraph.
AGENT_NODE = "agent"
TOOLS_NODE = "tools"

# State key that holds the conversation in MessagesState.
MESSAGES_KEY = "messages"
# State keys for the running summary of folded messages and the thread's token totals.
SUMMARY_KEY = "summary"
TOKEN_USAGE_KEY = "token_usage"

# Key of the payload the human node sends with interrupt().
QUESTION_KEY = "question"

# Joins names in messages and reports.
LIST_SEPARATOR = ", "

# Key of the parsed object in with_structured_output(include_raw=True) results.
PARSED_KEY = "parsed"
# Key of the raw AI message in the same results, which carries the token usage.
RAW_KEY = "raw"

# Run config keys LangChain reads for callback handlers and run metadata.
CALLBACKS_KEY = "callbacks"
METADATA_KEY = "metadata"

# Run config section LangGraph reads per run values from, and the keys the app sets there.
CONFIGURABLE_KEY = "configurable"
THREAD_ID_KEY = "thread_id"
USER_ID_KEY = "user_id"
RECURSION_LIMIT_KEY = "recursion_limit"
# Graph steps allowed per turn, enough for several tool rounds in two agents.
RECURSION_LIMIT = 50

# Pydantic dump mode that turns dates and enums into JSON safe values.
JSON_DUMP_MODE = "json"


class EmbedderType(StrEnum):
    """Embedding backends that get_embedder can build."""

    GEMINI = auto()
    OLLAMA = auto()


class DocumentSourceType(StrEnum):
    """Circular sources that get_source can build."""

    PARQUET = auto()


class SearchMode(StrEnum):
    """How circular search ranks chunks."""

    VECTOR = auto()
    # Vector and keyword rankings merged by Reciprocal Rank Fusion.
    HYBRID = auto()


class ChunkStoreType(StrEnum):
    """Chunk stores that get_chunk_store can build."""

    POSTGRES = auto()
