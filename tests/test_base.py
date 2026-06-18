import pandas as pd
import pytest

from qf.core.base import BaseModule


class ConcreteModule(BaseModule):
    def compute(self, data, **kwargs):
        return data * 2


class BadModule(BaseModule):
    def compute(self, data, **kwargs):
        return "not a dataframe"


class TestBaseModule:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            BaseModule(name="test")

    def test_concrete_run(self):
        mod = ConcreteModule(name="test", warmup=0)
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = mod.run(df)
        assert result["a"].tolist() == [2, 4, 6]

    def test_warmup_check(self):
        mod = ConcreteModule(name="test", warmup=10)
        df = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(ValueError, match="requires 10 warmup"):
            mod.run(df)

    def test_negative_warmup(self):
        with pytest.raises(ValueError, match="non-negative"):
            ConcreteModule(name="test", warmup=-1)

    def test_bad_return_type(self):
        mod = BadModule(name="test", warmup=0)
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(TypeError, match="must return a DataFrame"):
            mod.run(df)
