from dataclasses import asdict, dataclass, field
from typing import Any

@dataclass
class Measurement:
    value: float | None = None
    unit: str = ""
    status: str = "UNAVAILABLE"
    quality: str = "NOT_ASSESSED"
    method: str = ""
    details: dict[str, Any] = field(default_factory=dict)

@dataclass
class PersonAssessment:
    timestamp: float
    person_id: str = "RUDRA-P001"
    detected: bool = False
    posture: str = "UNKNOWN"
    fall_event: bool = False
    movement: str = "UNKNOWN"
    heart_rate: Measurement = field(default_factory=lambda: Measurement(unit="bpm", method="experimental_rppg"))
    respiratory_rate: Measurement = field(default_factory=lambda: Measurement(unit="breaths/min", method="experimental_chest_motion"))
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
