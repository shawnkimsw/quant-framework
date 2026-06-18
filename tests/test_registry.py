import pytest

from qf.core.factor import BaseFactor
from qf.core.registry import ModuleRegistry
from qf.core.signal import BaseSignal


class TestModuleRegistry:
    def setup_method(self):
        self.registry = ModuleRegistry()

    def test_resolve_valid_class(self):
        cls = self.registry.resolve(
            "qf.factors.momentum", "MomentumFactor", expected_base=BaseFactor
        )
        assert issubclass(cls, BaseFactor)

    def test_resolve_caches(self):
        cls1 = self.registry.resolve("qf.factors.momentum", "MomentumFactor")
        cls2 = self.registry.resolve("qf.factors.momentum", "MomentumFactor")
        assert cls1 is cls2

    def test_resolve_nonexistent_module(self):
        with pytest.raises(ModuleNotFoundError):
            self.registry.resolve("qf.factors.nonexistent", "Foo")

    def test_resolve_nonexistent_class(self):
        with pytest.raises(AttributeError, match="has no class"):
            self.registry.resolve("qf.factors.momentum", "NonExistent")

    def test_resolve_wrong_base(self):
        with pytest.raises(TypeError, match="not a subclass"):
            self.registry.resolve(
                "qf.factors.momentum", "MomentumFactor", expected_base=BaseSignal
            )

    def test_instantiate(self):
        instance = self.registry.instantiate(
            "qf.factors.momentum",
            "MomentumFactor",
            expected_base=BaseFactor,
            name="test_mom",
            lookback=10,
        )
        assert instance.name == "test_mom"

    def test_clear(self):
        self.registry.resolve("qf.factors.momentum", "MomentumFactor")
        assert len(self.registry._cache) > 0
        self.registry.clear()
        assert len(self.registry._cache) == 0
