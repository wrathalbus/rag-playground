from __future__ import annotations

from typing import Generic, TypeVar


T = TypeVar("T")


class PluginRegistry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._plugins: dict[str, T] = {}

    def register(self, name: str, plugin: T) -> None:
        self._plugins[name] = plugin

    def get(self, name: str) -> T:
        if name not in self._plugins:
            raise KeyError(f"{self.kind} '{name}' is not registered")
        return self._plugins[name]

    def list_names(self) -> list[str]:
        return sorted(self._plugins.keys())
