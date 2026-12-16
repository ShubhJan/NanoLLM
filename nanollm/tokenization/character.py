"""One ID per Unicode code point seen in training."""

from .serialization import Artifact, check_ids, check_text


class CharacterTokenizer(Artifact):
    kind = "character"

    def __init__(self):
        self.characters = ""
        self.ids = {}

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    def train(self, text: str) -> None:
        check_text(text)
        self._set_characters("".join(sorted(set(text))))

    def _set_characters(self, chars):
        self.characters = chars
        self.ids = {char: i for i, char in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        check_text(text)
        try:
            return [self.ids[char] for char in text]
        except KeyError as exc:
            raise ValueError(f"Unknown character {exc.args[0]!r}") from None

    def decode(self, token_ids: list[int]) -> str:
        check_ids(token_ids, self.vocab_size)
        return "".join(self.characters[i] for i in token_ids)

    def _state(self):
        return {"characters": self.characters}

    @classmethod
    def _restore(cls, state):
        chars = state["characters"]
        check_text(chars)
        if chars != "".join(sorted(set(chars))):
            raise ValueError("Expected sorted unique characters")
        tokenizer = cls()
        tokenizer._set_characters(chars)
        return tokenizer
