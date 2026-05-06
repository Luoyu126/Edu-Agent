"""Tests for LLM client parsing and URL normalization."""

from src.utils.llm_client import LLMClient, _normalize_base_url


def test_normalize_base_url_removes_chat_completion_suffix() -> None:
    """Provider endpoint should be normalized to OpenAI base URL style."""
    raw = "https://llm-center.ali.modelbest.cn/llm/v1/chat/completions"
    normalized = _normalize_base_url(raw)
    assert normalized == "https://llm-center.ali.modelbest.cn/llm/v1"


def test_parse_float_clamps_probability_range() -> None:
    """Scores should be clipped to [0, 1]."""
    assert LLMClient.parse_float("1.8") == 1.0
    assert LLMClient.parse_float("-0.1") == 0.0
    assert LLMClient.parse_float("0.42") == 0.42


def test_parse_path_json_supports_embedded_json_payload() -> None:
    """Path parser should extract JSON even with extra wrappers."""
    text = '模型输出: {"path": ["函数", "极限", "导数定义"]} 请采用该路径。'
    parsed = LLMClient.parse_path_json(text)
    assert parsed == ["函数", "极限", "导数定义"]
