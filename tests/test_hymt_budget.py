"""Regression tests for Khmer output truncation on Hy-MT2."""
import pytest

from shadow.components.llm_translate import LlamaTranslator


class Chat:
    def __init__(self):
        self.budgets = []
        self.window = 1024

    def tokenize(self, prompt):
        return list(range(100))

    def n_ctx(self):
        return self.window

    def create_chat_completion(self, **kwargs):
        budget = kwargs["max_tokens"]
        self.budgets.append(budget)
        reason = "length" if budget < 100 else "stop"
        return {"choices": [{"message": {"content": "សួស្តី"}, "finish_reason": reason}]}


def test_hymt_preserves_explicit_limits_and_cached_flags():
    translator = LlamaTranslator("mt-hymt2-1.8b-gguf", device="cpu")
    chat = translator._model = Chat()
    assert translator.translate(["你好"]) == ["សួស្តី"]
    assert translator.last_flags == [[]]
    for _ in range(2):
        translator.translate(["你好"], max_length=24)
        assert translator.last_flags == [["token_limit"]]
    translator.translate(["你好"])
    assert translator.last_flags == [[]]
    assert chat.budgets == [384, 24]


def test_hymt_context_headroom_and_invalid_limits():
    translator = LlamaTranslator("mt-hymt2-1.8b-gguf", device="cpu")
    chat = translator._model = Chat()
    chat.window = 180
    translator.translate(["你好", "谢谢"])
    assert chat.budgets == [48, 48]
    assert translator.last_flags == [["token_limit"], ["token_limit"]]
    chat.window = 120
    with pytest.raises(ValueError, match="SHADOW_LLM_CTX"):
        translator.translate(["晚安"])
    with pytest.raises(ValueError, match="positive"):
        translator.translate(["你好"], max_length=0)


def test_hymt_retries_only_length_stops_once_and_respects_limits():
    class LongChat(Chat):
        def create_chat_completion(self, **kwargs):
            assert kwargs["seed"] == 193
            self.budgets.append(kwargs["max_tokens"])
            done = kwargs["max_tokens"] >= 640
            return {"choices": [{"message": {"content": "សួស្តី។" if done else "សួ"},
                                 "finish_reason": "stop" if done else "length"}]}

    translator = LlamaTranslator("mt-hymt2-1.8b-gguf", device="cpu")
    chat = translator._model = LongChat()
    chat.window = 2048
    for _ in range(2):
        assert translator.translate(["你好"]) == ["សួស្តី។"]
        assert translator.last_flags == [[]]
    assert chat.budgets == [384, 1024]
    translator.translate(["你好"], max_length=384)
    assert translator.last_flags == [["token_limit"]]
    assert chat.budgets[-1] == 384
    translator.translate(["你好"], max_length=512)
    assert chat.budgets[-2:] == [384, 512]
    assert translator.last_flags == [["token_limit"]]
    chat.window = 600
    translator.translate(["晚安"])
    assert chat.budgets[-2:] == [384, 468]
    assert translator.last_flags == [["token_limit"]]
