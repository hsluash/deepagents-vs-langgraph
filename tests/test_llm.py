import pytest

from agentbench import llm
from agentbench.settings import Settings


def _capture(monkeypatch):
    calls = {}

    def fake_init(model, **kwargs):
        calls["model"], calls["kwargs"] = model, kwargs
        return object()

    monkeypatch.setattr(llm, "init_chat_model", fake_init)
    return calls


def test_default_has_no_endpoint_overrides(monkeypatch):
    calls = _capture(monkeypatch)
    llm.build_llm(Settings(_env_file=None))
    assert "base_url" not in calls["kwargs"] and "api_key" not in calls["kwargs"]
    assert "rate_limiter" not in calls["kwargs"]


def test_openai_compatible_endpoint_passes_url_and_key(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    s = Settings(
        _env_file=None,
        llm_model="openai:meta/llama-3.3-70b-instruct",
        llm_base_url="https://integrate.api.nvidia.com/v1",
        llm_api_key_env="NVIDIA_API_KEY",
        requests_per_second=0.5,
    )
    llm.build_llm(s)
    assert calls["model"] == "openai:meta/llama-3.3-70b-instruct"
    assert calls["kwargs"]["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert calls["kwargs"]["api_key"] == "nvapi-test"
    assert "rate_limiter" in calls["kwargs"]


def test_missing_key_variable_is_a_clear_error(monkeypatch):
    _capture(monkeypatch)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        llm.build_llm(Settings(_env_file=None, llm_api_key_env="NVIDIA_API_KEY"))


def test_real_model_object_builds_for_nim_without_network(monkeypatch):
    pytest.importorskip("langchain_openai", reason="needs the optional openai extra")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    s = Settings(
        _env_file=None,
        llm_model="openai:meta/llama-3.3-70b-instruct",
        llm_base_url="https://integrate.api.nvidia.com/v1",
        llm_api_key_env="NVIDIA_API_KEY",
    )
    model = llm.build_llm(s)
    assert type(model).__name__ == "ChatOpenAI"
