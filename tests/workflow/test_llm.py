import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

from helixforge import llm
from helixforge.models import LLMConfig


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
def test_real_langchain_connector_with_mocked_provider(api, monkeypatch):
    observed = []
    answer = {"action": "review", "reason": "Synthetic provider response"}

    def handler(request):
        body = json.loads(request.content)
        observed.append(body)
        assert body["model"] == "user-supplied-model-id"
        assert body["store"] is False
        if api == "responses":
            assert request.url.path == "/v1/responses"
            assert body["text"]["format"]["type"] == "json_schema"
            return httpx.Response(
                200,
                json={
                    "id": "resp_fixture",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": body["model"],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_fixture",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(answer),
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "tools": [],
                },
            )
        assert request.url.path == "/v1/chat/completions"
        assert body["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "id": "chat_fixture",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        llm,
        "ChatOpenAI",
        lambda **kwargs: ChatOpenAI(
            http_client=client,
            **kwargs,
        ),
    )
    monkeypatch.setenv("MODEL_TEST_KEY", "synthetic-secret")
    config = LLMConfig(
        model="user-supplied-model-id",
        base_url="https://example.test/v1",
        api_key_env="MODEL_TEST_KEY",
        api=api,
    )
    result = llm.decide(config, {"allowed_actions": ["review"]})
    assert result.action == "review"
    assert len(observed) == 1


def test_draft_preserves_scientific_inputs_and_limits(campaign, monkeypatch):
    patch = llm.CampaignDraft(
        name="draft",
        lengths=[50, 80],
        seed=99,
        methodology="Draft methodology",
        min_candidates=1,
        max_rounds=1,
    )
    monkeypatch.setattr(llm, "_interpret", lambda *args: patch)
    result = llm.interpret_request(LLMConfig(), "Make a smaller run", campaign)
    assert result.target == campaign.target
    assert result.routes == campaign.routes
    assert result.lengths == (50, 80)
    assert result.budget.max_rounds == 1
    patch.max_rounds = 100
    with pytest.raises(ValueError, match="authorized"):
        llm.interpret_request(LLMConfig(), "Increase budget", campaign)
