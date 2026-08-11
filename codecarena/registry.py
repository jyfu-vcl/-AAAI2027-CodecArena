"""Registries for tasks, prompts, and rewards."""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A minimal string-keyed registry with a decorator-based register API."""

    def __init__(self, kind: str = "object") -> None:
        self.kind = kind
        self._store: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator: register ``obj`` under ``name``. Raises on duplicate name."""

        def _decorator(obj: T) -> T:
            if name in self._store:
                raise KeyError(f"{self.kind} {name!r} already registered")
            self._store[name] = obj
            return obj

        return _decorator

    def get(self, name: str) -> T:
        if name not in self._store:
            raise KeyError(
                f"unknown {self.kind} {name!r}; registered: {sorted(self._store)}"
            )
        return self._store[name]

    def __contains__(self, name: object) -> bool:
        return name in self._store

    def __iter__(self) -> Iterator[str]:
        return iter(self._store)

    def names(self) -> list[str]:
        return sorted(self._store)


PROMPTS: "Registry" = Registry("prompt")
REWARDS: "Registry" = Registry("reward")
TASKS: "Registry" = Registry("task")
