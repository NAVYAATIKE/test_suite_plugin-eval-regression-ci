from rubriceval import BaseMetric
from rubriceval.core.results import MetricResult


class TimeoutMetric(BaseMetric):
    name = "timeout"

    def __init__(self, threshold_ms: int = 180_000):
        self.threshold_ms = threshold_ms

    def measure(self, test_case) -> MetricResult:
        latency = test_case.latency_ms or 0
        passed = latency <= self.threshold_ms
        return MetricResult(
            metric_name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=f"{'Pass' if passed else 'Timeout'}: {latency:.0f}ms (limit {self.threshold_ms}ms).",
        )
