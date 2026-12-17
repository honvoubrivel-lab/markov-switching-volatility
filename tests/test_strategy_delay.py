"""Le délai d'exécution doit être d'au moins 1 jour (protection contre le look-ahead)."""
import pandas as pd
import pytest
from msproj.strategy import strategy_returns


def _serie(v):
    return pd.Series(v, index=pd.bdate_range("2020-01-01", periods=5))


def test_delay_zero_refuse():
    with pytest.raises(ValueError):
        strategy_returns(_serie(0.01), _serie(1.0), _serie(0.0), {"delay": 0, "transaction_cost_bp": 10})


def test_delay_un_accepte():
    r = strategy_returns(_serie(0.01), _serie(1.0), _serie(0.0), {"delay": 1, "transaction_cost_bp": 10})
    assert len(r) == 4