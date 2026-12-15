"""Profile-driven O(1) incremental causal feature state backed by core.features.FeatureEngine."""

from __future__ import annotations

from core.features import CausalStreamState, FeatureEngine
from core.schema import DatasetProfile
from core.siem.schema import EventRecord


class StreamFeatureState:
    """Thin adapter binding EventRecord to CausalStreamState with guaranteed batch parity."""

    def __init__(
        self,
        profile: DatasetProfile,
        *,
        fail_window: int = 5,
        fast_switch_sec: int = 7200,
    ) -> None:
        self.profile = profile
        self.engine = FeatureEngine(
            profile,
            fail_window=fail_window,
            fast_switch_sec=fast_switch_sec,
        )
        self._state: CausalStreamState = self.engine.create_stream_state()

    def reset(self) -> None:
        self._state.reset()

    def update_and_extract(self, event: EventRecord) -> tuple[dict[str, float], dict[str, str]]:
        return self._state.update_and_extract(event.fields, timestamp=event.timestamp)
