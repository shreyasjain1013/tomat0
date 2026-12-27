import asyncio
from dataclasses import dataclass, field
from enum import Enum
import time


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass
class _ProviderCircuit:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float = 0.0
    half_open_in_flight: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class CircuitBreakerRegistry:
    """3-state Circuit Breaker: CLOSED -> 3 failures -> OPEN (30s) -> HALF_OPEN -> CLOSED/OPEN."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._circuits: dict[str, _ProviderCircuit] = {}

    def _get(self, provider: str) -> _ProviderCircuit:
        if provider not in self._circuits:
            self._circuits[provider] = _ProviderCircuit()
        return self._circuits[provider]

    async def can_execute(self, provider: str) -> bool:
        circuit = self._get(provider)
        async with circuit.lock:
            if circuit.state == CircuitState.CLOSED:
                return True
            if circuit.state == CircuitState.OPEN:
                if time.monotonic() - circuit.opened_at >= self.recovery_timeout_s:
                    circuit.state = CircuitState.HALF_OPEN
                    circuit.half_open_in_flight = True
                    return True
                return False
            # HALF_OPEN: allow only one probe at a time
            if not circuit.half_open_in_flight:
                circuit.half_open_in_flight = True
                return True
            return False

    async def record_success(self, provider: str) -> None:
        circuit = self._get(provider)
        async with circuit.lock:
            circuit.state = CircuitState.CLOSED
            circuit.consecutive_failures = 0
            circuit.half_open_in_flight = False

    async def record_failure(self, provider: str) -> None:
        circuit = self._get(provider)
        async with circuit.lock:
            circuit.half_open_in_flight = False
            if circuit.state == CircuitState.HALF_OPEN:
                circuit.state = CircuitState.OPEN
                circuit.opened_at = time.monotonic()
                return

            circuit.consecutive_failures += 1
            if circuit.consecutive_failures >= self.failure_threshold:
                circuit.state = CircuitState.OPEN
                circuit.opened_at = time.monotonic()

    def get_status(self, provider: str) -> dict[str, object]:
        circuit = self._get(provider)
        return {
            "state": circuit.state.value,
            "consecutive_failures": circuit.consecutive_failures,
        }
