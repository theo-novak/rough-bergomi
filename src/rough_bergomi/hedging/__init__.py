"""Deep hedging of options under rough Bergomi, with BS/model-delta benchmarks."""

from .deep_hedge import HedgeComparison, train_deep_hedge

__all__ = ["HedgeComparison", "train_deep_hedge"]
