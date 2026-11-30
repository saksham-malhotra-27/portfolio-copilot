"""Values shared by two or more modules."""

# Average year length including leap years.
DAYS_PER_YEAR = 365.25

MIN_PRICES_FOR_RETURN = 2
MIN_PRICES_FOR_VOLATILITY = 3

HUMAN_NODE = "human"
AGENT_NODE = "agent"
TOOLS_NODE = "tools"

# State key that holds the conversation in MessagesState.
MESSAGES_KEY = "messages"

# Key of the payload the human node sends with interrupt().
QUESTION_KEY = "question"
