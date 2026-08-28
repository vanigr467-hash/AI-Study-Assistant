import sys
import types
import pydantic

# Patch pydantic root_validator for Pydantic 2.10+ compatibility with CrewAI
try:
    _orig_root_validator = pydantic.root_validator
    def _patched_root_validator(*args, **kwargs):
        if "skip_on_failure" not in kwargs and not kwargs.get("pre", False):
            kwargs["skip_on_failure"] = True
        return _orig_root_validator(*args, **kwargs)

    pydantic.root_validator = _patched_root_validator
    if hasattr(pydantic, "v1"):
        pydantic.v1.root_validator = _patched_root_validator
except Exception:
    pass

def _apply_crewai_langchain_compat():
    """Compatibility layer for CrewAI on modern LangChain & Python 3.14."""
    class DummyClass:
        def __init__(self, *args, **kwargs):
            pass
        def parse(self, text):
            return text
        def invoke(self, *args, **kwargs):
            return ""

    dummy_fn_str = lambda *args, **kwargs: ""
    dummy_fn_list = lambda *args, **kwargs: []

    # Map pydantic_v1 to standard pydantic
    sys.modules["langchain_core.pydantic_v1"] = pydantic

    # Shim pkg_resources if missing in setuptools 84+
    if "pkg_resources" not in sys.modules:
        mod_pkg = types.ModuleType("pkg_resources")
        class Dist:
            version = "0.11.2"
        mod_pkg.get_distribution = lambda d: Dist()
        sys.modules["pkg_resources"] = mod_pkg

    try:
        from langchain_core.tools import StructuredTool, Tool
    except Exception:
        StructuredTool = DummyClass
        Tool = DummyClass

    try:
        from langchain_core.prompts import PromptTemplate, BasePromptTemplate
    except Exception:
        PromptTemplate = DummyClass
        BasePromptTemplate = DummyClass

    try:
        from langchain_core.output_parsers import PydanticOutputParser
    except Exception:
        PydanticOutputParser = DummyClass

    shims = {
        "langchain.agents": {
            "AgentExecutor": DummyClass,
            "RunnableAgent": DummyClass,
            "ExceptionTool": DummyClass,
            "InvalidTool": DummyClass,
            "create_openai_tools_agent": lambda *a, **k: None,
        },
        "langchain.agents.agent": {
            "RunnableAgent": DummyClass,
            "AgentExecutor": DummyClass,
            "ExceptionTool": DummyClass,
            "InvalidTool": DummyClass,
        },
        "langchain.agents.tools": {
            "InvalidTool": DummyClass,
            "ExceptionTool": DummyClass,
        },
        "langchain.agents.format_scratchpad": {
            "format_log_to_str": dummy_fn_str,
            "format_to_openai_tool_messages": dummy_fn_list,
        },
        "langchain.agents.format_scratchpad.openai_tools": {
            "format_to_openai_tool_messages": dummy_fn_list,
        },
        "langchain.agents.output_parsers": {
            "ReActSingleInputOutputParser": DummyClass,
            "OpenAIToolsAgentOutputParser": DummyClass,
        },
        "langchain.agents.output_parsers.openai_tools": {
            "OpenAIToolsAgentOutputParser": DummyClass,
        },
        "langchain.agents.output_parsers.react_single_input": {
            "ReActSingleInputOutputParser": DummyClass,
        },
        "langchain.callbacks": {
            "CallbackManagerForChainRun": DummyClass,
        },
        "langchain.callbacks.manager": {
            "CallbackManagerForChainRun": DummyClass,
        },
        "langchain.memory": {
            "ConversationSummaryMemory": DummyClass,
            "ConversationBufferMemory": DummyClass,
        },
        "langchain.output_parsers": {
            "PydanticOutputParser": PydanticOutputParser,
        },
        "langchain.prompts": {
            "PromptTemplate": PromptTemplate,
            "BasePromptTemplate": BasePromptTemplate,
        },
        "langchain.tools": {
            "Tool": Tool,
            "StructuredTool": StructuredTool,
            "tool": lambda *a, **k: (lambda f: f),
        },
        "langchain.tools.render": {
            "render_text_description": dummy_fn_str,
        },
        "langchain_openai": {
            "ChatOpenAI": DummyClass,
            "OpenAIEmbeddings": DummyClass,
        }
    }

    for mod_name, attrs in shims.items():
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            mod.__path__ = []
            sys.modules[mod_name] = mod
        mod = sys.modules[mod_name]
        for attr_name, attr_val in attrs.items():
            if not hasattr(mod, attr_name):
                setattr(mod, attr_name, attr_val)

_apply_crewai_langchain_compat()

# Backend package initialization for AI Study Assistant
