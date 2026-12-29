"""A fake model for tests: no network, no cost, always the same answer."""

from app.models.base import LLMProvider, LLMResponse


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, model: str = "fake-model", reply: str = "This is a fake reply.") -> None:
        super().__init__(model)
        self.reply = reply
        self.prompts: list[str] = []  # lets tests check what was sent

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=self.reply, provider=self.name, model=self.model)
