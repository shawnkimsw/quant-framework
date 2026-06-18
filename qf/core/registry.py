from __future__ import annotations

import importlib
from typing import Any

from qf.core.base import BaseModule


class ModuleRegistry:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], type] = {}

    def resolve(self, module_path: str, class_name: str, expected_base: type | None = None) -> type:
        key = (module_path, class_name)
        if key in self._cache:
            return self._cache[key]

        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name, None)
        if cls is None:
            raise AttributeError(f"module '{module_path}' has no class '{class_name}'")

        if expected_base is not None and not issubclass(cls, expected_base):
            raise TypeError(
                f"'{class_name}' is not a subclass of {expected_base.__name__}"
            )

        self._cache[key] = cls
        return cls

    def instantiate(
        self,
        module_path: str,
        class_name: str,
        expected_base: type | None = None,
        **kwargs: Any,
    ) -> BaseModule:
        cls = self.resolve(module_path, class_name, expected_base)
        return cls(**kwargs)

    def clear(self) -> None:
        self._cache.clear()


registry = ModuleRegistry()
