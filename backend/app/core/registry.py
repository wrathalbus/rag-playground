"""
A registry module to handle runtime pluggability of components.

Allows dynamic registration and retrieval of embedding adapters,
vector store adapters, retrievers, and RAG pipelines.
"""
from __future__ import annotations

import logging
from typing import Generic, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


class PluginRegistry(Generic[T]):
    """
    A generic registry for managing component plugins.

    Attributes:
        kind (str): The name/type of plugins stored (e.g., 'embedding', 'pipeline').
    """

    def __init__(self, kind: str) -> None:
        """
        Initialize the plugin registry.

        Args:
            kind (str): The category identifier for logging and error reporting.
        """
        self.kind = kind
        self._plugins: dict[str, T] = {}
        logger.debug("Created PluginRegistry for kind='%s'", kind)

    def register(self, name: str, plugin: T) -> None:
        """
        Register a new plugin instance by name.

        Args:
            name (str): The identifier to map to the plugin instance.
            plugin (T): The plugin instance to register.
        """
        self._plugins[name] = plugin
        logger.info("Successfully registered plugin: name='%s' under registry kind='%s'", name, self.kind)

    def get(self, name: str) -> T:
        """
        Retrieve a registered plugin instance by name.

        Args:
            name (str): The identifier of the plugin to retrieve.

        Returns:
            T: The registered plugin instance.

        Raises:
            KeyError: If no plugin is registered under that name.
        """
        if name not in self._plugins:
            logger.error("Failed to retrieve plugin: name='%s' is not registered in kind='%s'", name, self.kind)
            raise KeyError(f"{self.kind} '{name}' is not registered")
        logger.debug("Retrieved plugin: name='%s' from kind='%s'", name, self.kind)
        return self._plugins[name]

    def list_names(self) -> list[str]:
        """
        List all registered plugin names in sorted order.

        Returns:
            list[str]: Sorted list of registered plugin identifiers.
        """
        names = sorted(self._plugins.keys())
        logger.debug("Listed plugin names for kind='%s': %s", self.kind, names)
        return names
