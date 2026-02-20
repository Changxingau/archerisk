"""Framework adapter entrypoints.

In this package, the default runner uses the native lightweight baseline with
framework-level *effect parameters* (see frameworks.py).

If you want to execute episodes through real orchestration libraries (AutoGen,
CrewAI, LangGraph), implement the same EpisodeEvent logging contract.
"""


from .autogen_adapter import AutoGenAdapter
from .crewai_adapter import CrewAIAdapter
from .langgraph_adapter import LangGraphAdapter
