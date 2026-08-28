import os
from typing import Optional, Any
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")

def get_groq_api_key(override_key: Optional[str] = None) -> Optional[str]:
    """Retrieve Groq API key from argument or environment."""
    key = override_key or os.getenv("GROQ_API_KEY", "")
    if not key or key.startswith("your_"):
        return None
    return key

def validate_groq_config(api_key: Optional[str] = None) -> bool:
    """Check if Groq API key is present."""
    key = get_groq_api_key(api_key)
    return key is not None and len(key) > 5

def get_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None
) -> Any:
    """
    Initialize and return LLM instance compatible with CrewAI and LangChain.
    
    Uses Groq provider via CrewAI LLM wrapper.
    """
    key = get_groq_api_key(api_key)
    target_model = model_name or DEFAULT_MODEL_NAME

    if not key:
        raise ValueError("Groq API key is missing. Please set GROQ_API_KEY in .env or Settings.")

    try:
        from crewai import LLM
        # CrewAI native LLM format for Groq: "groq/llama-3.3-70b-versatile"
        if not target_model.startswith("groq/"):
            groq_model_identifier = f"groq/{target_model}"
        else:
            groq_model_identifier = target_model

        llm_instance = LLM(
            model=groq_model_identifier,
            temperature=temperature,
            api_key=key
        )
        return llm_instance
    except Exception as e:
        print(f"Fallback to ChatGroq or LangChain LLM due to: {e}")
        try:
            from langchain_groq import ChatGroq
            return ChatGroq(
                model_name=target_model,
                temperature=temperature,
                groq_api_key=key
            )
        except Exception as fallback_err:
            raise RuntimeError(f"Failed to initialize Groq LLM: {fallback_err}")
