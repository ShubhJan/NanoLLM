"""Common validation and versioned, deterministic JSON artifacts."""

import json
from pathlib import Path


def check_text(text):
    if not isinstance(text, str):
        raise TypeError("Expected a string")


def check_ids(ids, size):
    if not isinstance(ids, list):
        raise TypeError("Expected a list of token IDs")
    for token in ids:
        if type(token) is not int:
            raise TypeError("Token IDs must be integers")
        if not 0 <= token < size:
            raise ValueError(f"Invalid token ID {token}")


class Artifact:
    def save(self, path):
        record = {"version": 1, "type": self.kind, **self._state()}
        Path(path).write_bytes((json.dumps(record, sort_keys=True) + "\n").encode())

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_bytes())
        if not isinstance(record, dict) or record.get("type") != cls.kind:
            raise ValueError("Wrong tokenizer type")
        if type(record.get("version")) is not int or record["version"] != 1:
            raise ValueError("Unsupported tokenizer version")
        return cls._restore(record)
