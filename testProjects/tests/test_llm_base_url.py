from app.utils.llm import GroqChatClient


def test_base_url_normalization_for_openai_v1_input() -> None:
    client = GroqChatClient(
        api_key="",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
    )
    assert client._groq_sdk_base_url == "https://api.groq.com"
    assert client._openai_base_url == "https://api.groq.com/openai/v1"


def test_base_url_normalization_for_root_input() -> None:
    client = GroqChatClient(
        api_key="",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com",
    )
    assert client._groq_sdk_base_url == "https://api.groq.com"
    assert client._openai_base_url == "https://api.groq.com/openai/v1"
