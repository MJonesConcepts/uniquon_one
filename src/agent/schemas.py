"""Pydantic models for all agent envelopes and payloads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Inbound sensor payloads (Unreal → Python)
# ---------------------------------------------------------------------------


class SensorVisualPayload(BaseModel):
    type: str = "sensor.visual"
    frame_id: int
    detected_objects: List[Dict[str, Any]]
    camera_pose: Dict[str, Any]
    image: Optional[Any] = None  # optional raw


class SensorAudioPayload(BaseModel):
    type: str = "sensor.audio"
    sound_events: List[Any]
    speech_text: Optional[str] = None
    timestamp: Optional[str] = None
    audio_chunk: Optional[Any] = None


class SensorTactilePayload(BaseModel):
    type: str = "sensor.tactile"
    collision_events: List[Any]
    contact_force: Union[int, float]
    material_tags: List[str]
    timestamp: Optional[str] = None


class SensorOlfactoryPayload(BaseModel):
    type: str = "sensor.olfactory"
    gas_type: str
    concentration: Union[int, float]
    threshold_flags: List[str]
    timestamp: Optional[str] = None


class WorldStatePayload(BaseModel):
    type: str = "world.state"
    entities: List[Any]
    positions: Dict[str, Any]
    velocities: Dict[str, Any]
    tags: Dict[str, Any]
    environmental_flags: List[str]


class InjuryZone(BaseModel):
    zone: str
    severity: float = Field(ge=0.0, le=1.0)


class BodyStatePayload(BaseModel):
    """Inbound from Unreal: agent's physical body state."""
    type: str = "body.state"
    health: float = Field(ge=0.0, le=1.0)
    current_stamina: float = Field(ge=0.0, le=1.0)
    max_stamina: float = Field(ge=0.0, le=1.0, default=1.0)
    injury_zones: List[Dict[str, Any]] = Field(default_factory=list)
    temperature_exposure: float = Field(default=0.5)  # 0=freezing, 0.5=comfortable, 1=burning
    is_sheltered: bool = False
    is_near_companion: bool = False


class BodyAssessmentPayload(BaseModel):
    """Internal: computed homeostatic drive levels and body constraints."""
    hunger: float = Field(ge=0.0, le=1.0)
    thirst: float = Field(ge=0.0, le=1.0)
    fatigue: float = Field(ge=0.0, le=1.0)
    stamina: float = Field(ge=0.0, le=1.0)
    pain: float = Field(ge=0.0, le=1.0)
    bladder_pressure: float = Field(ge=0.0, le=1.0)
    temperature_comfort: float = Field(ge=0.0, le=1.0)
    social_need: float = Field(ge=0.0, le=1.0)
    morale: float = Field(ge=0.0, le=1.0)
    health: float = Field(ge=0.0, le=1.0)
    movement_penalty: float = Field(ge=0.0, le=1.0)
    max_speed_factor: float = Field(ge=0.0, le=1.0)
    can_sprint: bool = True
    gait_hint: str = "normal"  # normal, fatigued, limp, crawl
    critical_needs: List[str] = Field(default_factory=list)


# Map event type string → pydantic model
SENSOR_MODEL_MAP: Dict[str, type[BaseModel]] = {
    "sensor.visual": SensorVisualPayload,
    "sensor.audio": SensorAudioPayload,
    "sensor.tactile": SensorTactilePayload,
    "sensor.olfactory": SensorOlfactoryPayload,
    "world.state": WorldStatePayload,
    "body.state": BodyStatePayload,
}


# ---------------------------------------------------------------------------
# Internal blackboard payloads
# ---------------------------------------------------------------------------


class ValueAssessmentPayload(BaseModel):
    core_values: Any  # tuple in code, list in JSON
    adaptive_values: Dict[str, float] = Field(default_factory=dict)
    risk_pressure: float = 0.0
    novelty: float = 0.0


class EmotionStatePayload(BaseModel):
    valence: float
    arousal: float
    dominance: float
    uncertainty: float
    urgency_pressure: float
    social_warmth: float
    playfulness: float
    conflict_pressure: float
    risk_posture: str
    verification_bias: float
    helpfulness_bias: float
    comms_style: str
    humor_enabled: bool


class ImaginationResultPayload(BaseModel):
    candidates: List[Dict[str, Any]] = Field(default_factory=list)


class DecisionDraftPayload(BaseModel):
    proposed_action: Dict[str, Any]
    rationale: str
    inputs: Dict[str, Any] = Field(default_factory=dict)


class DecisionChallengePayload(BaseModel):
    reason: str
    recommendation: Optional[Dict[str, Any]] = None


class DecisionCommitPayload(BaseModel):
    proposed_action: Dict[str, Any]
    rationale: str
    inputs: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Autonomy / Goal system payloads
# ---------------------------------------------------------------------------


class Goal(BaseModel):
    """A single goal in the agent's goal stack."""
    goal_id: str
    goal_type: str  # self_care, cooperate, lead, explore, investigate, social
    target: Optional[str] = None  # entity id, location, or None
    priority: float = Field(ge=0.0, le=1.0, default=0.5)
    source: str = "internal"  # what generated this goal (body, world_model, player, curiosity)
    reason: str = ""
    status: str = "active"  # active, completed, expired, abandoned
    expiry_ticks: Optional[int] = None  # auto-expire after N ticks, None = persistent
    created_tick: int = 0

    @field_validator("goal_type")
    @classmethod
    def goal_type_must_be_valid(cls, v: str) -> str:
        valid = {"self_care", "cooperate", "lead", "explore", "investigate", "social"}
        if v not in valid:
            raise ValueError(f"unknown goal_type '{v}', expected one of {sorted(valid)}")
        return v

    @field_validator("status")
    @classmethod
    def status_must_be_valid(cls, v: str) -> str:
        valid = {"active", "completed", "expired", "abandoned"}
        if v not in valid:
            raise ValueError(f"unknown status '{v}', expected one of {sorted(valid)}")
        return v


class GoalActivePayload(BaseModel):
    """Published each tick: the agent's current goal stack."""
    goals: List[Dict[str, Any]] = Field(default_factory=list)
    active_goal: Optional[Dict[str, Any]] = None
    stance: str = "cooperate"  # cooperate, lead, independent, rejoin


class StanceUpdatePayload(BaseModel):
    """Published when the agent's cooperation stance changes."""
    previous_stance: str
    new_stance: str
    reason: str
    trigger_goal: Optional[str] = None  # goal_id that caused the change


# ---------------------------------------------------------------------------
# Envelope model
# ---------------------------------------------------------------------------

STANDARD_KINDS = {
    "sensor.raw",
    "claim.observation",
    "value.assessment",
    "emotion.state",
    "decision.draft",
    "decision.challenge",
    "decision.commit",
    "imagination.request",
    "imagination.result",
    "core_adjustment.request",
    "core_adjustment.decision",
    "world.state",
    "body.state",
    "body.assessment",
    "goal.active",
    "stance.update",
}


class EnvelopeModel(BaseModel):
    msg_id: str
    ts: str
    window_id: int
    source: str
    kind: str
    payload: Dict[str, Any]
    confidence: float = Field(ge=0.0, le=1.0)
    priority: int

    @field_validator("kind")
    @classmethod
    def kind_must_be_standard(cls, v: str) -> str:
        if v not in STANDARD_KINDS:
            raise ValueError(f"unknown kind '{v}', expected one of {sorted(STANDARD_KINDS)}")
        return v
