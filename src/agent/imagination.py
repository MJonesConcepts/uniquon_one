"""
Enhanced Imagination Engine with multi-step lookahead and branching scenarios.

This module extends the basic imagination rollout to support:
- Multi-step lookahead (planning N steps ahead)
- Branching action sequences
- Value-based scoring of future states
- Uncertainty modeling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import random


@dataclass
class ImaginedStep:
    """A single imagined action and its predicted outcome."""
    step_index: int
    action: Dict[str, Any]
    predicted_state: Dict[str, Any]  # Predicted world state after action
    value_score: float  # How well this state satisfies core values
    uncertainty: float  # Confidence in prediction (0=certain, 1=uncertain)
    reasoning: str  # Human-readable explanation


@dataclass
class ImaginedScenario:
    """A branch of imagined actions leading to a final outcome."""
    scenario_id: str
    steps: List[ImaginedStep] = field(default_factory=list)
    total_value: float = 0.0
    total_uncertainty: float = 0.0
    risk_assessment: str = "unknown"  # "low", "medium", "high"
    final_state: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "steps": [
                {
                    "step_index": s.step_index,
                    "action": s.action,
                    "predicted_state": s.predicted_state,
                    "value_score": s.value_score,
                    "uncertainty": s.uncertainty,
                    "reasoning": s.reasoning,
                }
                for s in self.steps
            ],
            "total_value": self.total_value,
            "total_uncertainty": self.total_uncertainty,
            "risk_assessment": self.risk_assessment,
            "final_state": self.final_state,
        }


@dataclass 
class ImaginationConfig:
    """Configuration for imagination engine."""
    max_lookahead_steps: int = 3  # How many steps to plan ahead
    branching_factor: int = 3  # Number of action branches to consider
    uncertainty_decay: float = 0.2  # How much uncertainty increases per step
    min_uncertainty: float = 0.1  # Base uncertainty
    value_weight_present: float = 0.6  # Weight for immediate value
    value_weight_future: float = 0.4  # Weight for future value


class WorldModelSimulator:
    """
    Simulates world state changes based on actions.
    This is a simplified model - in production this would be more sophisticated.
    """
    
    # Action effects on world state
    ACTION_EFFECTS = {
        "move_forward": {
            "position_delta": {"x": 1.0, "y": 0.0, "z": 0.0},
            "risk_delta": 0.1,
            "novelty_delta": 0.1,
        },
        "move_backward": {
            "position_delta": {"x": -1.0, "y": 0.0, "z": 0.0},
            "risk_delta": -0.05,
            "novelty_delta": 0.05,
        },
        "move_left": {
            "position_delta": {"x": 0.0, "y": -1.0, "z": 0.0},
            "risk_delta": 0.0,
            "novelty_delta": 0.1,
        },
        "move_right": {
            "position_delta": {"x": 0.0, "y": 1.0, "z": 0.0},
            "risk_delta": 0.0,
            "novelty_delta": 0.1,
        },
        "rest": {
            "position_delta": {"x": 0.0, "y": 0.0, "z": 0.0},
            "risk_delta": -0.1,
            "novelty_delta": 0.0,
            "stamina_delta": 0.3,
        },
        "consume_food": {
            "position_delta": {"x": 0.0, "y": 0.0, "z": 0.0},
            "risk_delta": -0.05,
            "novelty_delta": 0.0,
            "hunger_delta": -0.5,
        },
        "consume_water": {
            "position_delta": {"x": 0.0, "y": 0.0, "z": 0.0},
            "risk_delta": -0.05,
            "novelty_delta": 0.0,
            "thirst_delta": -0.5,
        },
        "investigate": {
            "position_delta": {"x": 0.5, "y": 0.0, "z": 0.0},
            "risk_delta": 0.15,
            "novelty_delta": 0.3,
        },
        "look_at": {
            "position_delta": {"x": 0.0, "y": 0.0, "z": 0.0},
            "risk_delta": 0.0,
            "novelty_delta": 0.1,
        },
        "interact": {
            "position_delta": {"x": 0.0, "y": 0.0, "z": 0.0},
            "risk_delta": 0.1,
            "novelty_delta": 0.2,
        },
    }
    
    def __init__(self):
        self.action_variations = {
            "move": ["move_forward", "move_backward", "move_left", "move_right"],
            "rest": ["rest"],
            "consume": ["consume_food", "consume_water"],
            "investigate": ["investigate"],
            "look": ["look_at"],
            "interact": ["interact"],
        }
    
    def predict_next_state(
        self, 
        current_state: Dict[str, Any], 
        action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Predict the next world state after an action.
        Returns (predicted_state, uncertainty).
        """
        action_type = action.get("type", "")
        action_name = self._normalize_action(action_type)
        
        # Copy current state
        new_state = dict(current_state)
        
        # Apply action effects
        if action_name in self.ACTION_EFFECTS:
            effects = self.ACTION_EFFECTS[action_name]
            
            # Update position
            if "position" in new_state and "position_delta" in effects:
                pos = new_state["position"]
                delta = effects["position_delta"]
                new_state["position"] = {
                    "x": pos.get("x", 0) + delta.get("x", 0),
                    "y": pos.get("y", 0) + delta.get("y", 0),
                    "z": pos.get("z", 0) + delta.get("z", 0),
                }
            
            # Update risk
            new_state["risk"] = max(0.0, min(1.0, 
                new_state.get("risk", 0.0) + effects.get("risk_delta", 0.0)
            ))
            
            # Update novelty
            new_state["novelty"] = max(0.0, min(1.0,
                new_state.get("novelty", 0.0) + effects.get("novelty_delta", 0.0)
            ))
            
            # Update body states if present
            if "body_state" in new_state:
                body = dict(new_state["body_state"])
                if "stamina_delta" in effects:
                    body["stamina"] = max(0.0, min(1.0, 
                        body.get("stamina", 0.5) + effects["stamina_delta"]
                    ))
                if "hunger_delta" in effects:
                    body["hunger"] = max(0.0, min(1.0,
                        body.get("hunger", 0.0) + effects["hunger_delta"]
                    ))
                if "thirst_delta" in effects:
                    body["thirst"] = max(0.0, min(1.0,
                        body.get("thirst", 0.0) + effects["thirst_delta"]
                    ))
                new_state["body_state"] = body
        
        # Calculate uncertainty (increases with more changes)
        uncertainty = 0.2  # Base uncertainty
        
        return new_state, uncertainty
    
    def get_action_variations(self, action_type: str) -> List[str]:
        """Get possible variations of an action type."""
        base_type = action_type.replace("action.", "").split("_")[0]
        return self.action_variations.get(base_type, [action_type])
    
    def _normalize_action(self, action_type: str) -> str:
        """Normalize action type to effect key."""
        mapping = {
            "action.move_forward": "move_forward",
            "action.move_backward": "move_backward", 
            "action.move_left": "move_left",
            "action.move_right": "move_right",
            "action.move": "move_forward",  # Default
            "action.rest": "rest",
            "action.consume": "consume_food",
            "action.investigate": "investigate",
            "action.look": "look_at",
            "action.interact": "interact",
        }
        return mapping.get(action_type, "move_forward")


class EnhancedImaginationEngine:
    """
    Multi-step lookahead imagination with branching scenarios.
    
    Generates multiple potential futures and scores them against
    the agent's values to aid decision-making.
    """
    
    def __init__(self, config: Optional[ImaginationConfig] = None):
        self.config = config or ImaginationConfig()
        self.simulator = WorldModelSimulator()
        self._scenario_counter = 0
    
    def generate_scenarios(
        self,
        current_state: Dict[str, Any],
        available_actions: List[Dict[str, Any]],
        body_state: Optional[Dict[str, Any]] = None,
    ) -> List[ImaginedScenario]:
        """
        Generate multiple branching scenarios from current state.
        
        Args:
            current_state: Current world model state
            available_actions: List of possible actions to consider
            body_state: Optional body state for constraint checking
            
        Returns:
            List of imagined scenarios, each with multiple steps
        """
        scenarios = []
        
        # Get candidate actions (filtered by body constraints)
        candidates = self._filter_actions_by_body(available_actions, body_state)
        
        if not candidates:
            return scenarios
        
        # Generate branching scenarios
        for action in candidates[:self.config.branching_factor]:
            scenario = self._simulate_scenario(
                current_state=current_state,
                initial_action=action,
                all_candidates=candidates,
            )
            if scenario:
                scenarios.append(scenario)
        
        # Sort by total value (descending)
        scenarios.sort(key=lambda s: s.total_value, reverse=True)
        
        return scenarios
    
    def _filter_actions_by_body(
        self,
        actions: List[Dict[str, Any]],
        body_state: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Filter actions based on body state constraints."""
        if not body_state:
            return actions
        
        filtered = []
        
        for action in actions:
            action_type = action.get("type", "")
            
            # Check stamina constraint for movement
            if "move" in action_type:
                stamina = body_state.get("stamina", 1.0)
                if stamina < 0.1:
                    continue  # Too tired to move
                # Reduce speed if fatigued
                if stamina < 0.3:
                    action = dict(action)
                    action["speed"] = action.get("speed", 0.5) * 0.5
            
            # Check pain constraint
            pain = body_state.get("pain", 0.0)
            if pain > 0.7 and "move" in action_type:
                action = dict(action)
                action["gait_hint"] = "limping"
            
            filtered.append(action)
        
        return filtered if filtered else actions
    
    def _simulate_scenario(
        self,
        current_state: Dict[str, Any],
        initial_action: Dict[str, Any],
        all_candidates: List[Dict[str, Any]],
    ) -> Optional[ImaginedScenario]:
        """Simulate a multi-step scenario starting with initial_action."""
        self._scenario_counter += 1
        scenario = ImaginedScenario(
            scenario_id=f"scenario_{self._scenario_counter}"
        )
        
        # Current simulated state
        sim_state = dict(current_state)
        accumulated_uncertainty = self.config.min_uncertainty
        
        # First step - use the designated action
        step, sim_state, uncertainty = self._simulate_step(
            sim_state, initial_action, 0
        )
        scenario.steps.append(step)
        accumulated_uncertainty += uncertainty
        
        # Subsequent steps - explore different branches
        for i in range(1, self.config.max_lookahead_steps):
            # Choose action based on exploration vs exploitation
            if random.random() < 0.3:  # 30% exploration
                next_action = random.choice(all_candidates)
            else:  # 70% exploitation - choose best known
                next_action = self._choose_best_action(sim_state, all_candidates)
            
            step, sim_state, uncertainty = self._simulate_step(
                sim_state, next_action, i
            )
            scenario.steps.append(step)
            accumulated_uncertainty += uncertainty * (1 + self.config.uncertainty_decay * i)
        
        # Calculate totals
        scenario.total_value = sum(s.value_score for s in scenario.steps)
        scenario.total_uncertainty = accumulated_uncertainty / len(scenario.steps)
        scenario.final_state = sim_state
        
        # Assess risk
        if scenario.total_uncertainty > 0.6:
            scenario.risk_assessment = "high"
        elif scenario.total_uncertainty > 0.3:
            scenario.risk_assessment = "medium"
        else:
            scenario.risk_assessment = "low"
        
        return scenario
    
    def _simulate_step(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step_index: int,
    ) -> Tuple[ImaginedStep, Dict[str, Any], float]:
        """Simulate a single step and return the result."""
        # Predict next state
        next_state, uncertainty = self.simulator.predict_next_state(state, action)
        
        # Score the action against values
        value_score = self._score_state(next_state)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(action, state, next_state)
        
        step = ImaginedStep(
            step_index=step_index,
            action=action,
            predicted_state=next_state,
            value_score=value_score,
            uncertainty=uncertainty,
            reasoning=reasoning,
        )
        
        return step, next_state, uncertainty
    
    def _score_state(self, state: Dict[str, Any]) -> float:
        """
        Score a state based on core values.
        Returns value between -1.0 (very bad) and 1.0 (very good).
        """
        score = 0.0
        
        # Risk penalty (high risk = negative)
        risk = state.get("risk", 0.0)
        score -= risk * 0.4
        
        # Novelty bonus (some novelty is good)
        novelty = state.get("novelty", 0.0)
        score += min(novelty * 0.2, 0.2)
        
        # Body state scoring
        if "body_state" in state:
            body = state["body_state"]
            
            # Hunger penalty
            hunger = body.get("hunger", 0.0)
            score -= hunger * 0.3
            
            # Thirst penalty  
            thirst = body.get("thirst", 0.0)
            score -= thirst * 0.35
            
            # Fatigue penalty
            fatigue = body.get("fatigue", 0.0)
            score -= fatigue * 0.25
            
            # Pain penalty
            pain = body.get("pain", 0.0)
            score -= pain * 0.5
            
            # High stamina bonus
            stamina = body.get("stamina", 0.5)
            if stamina > 0.7:
                score += 0.1
        
        # Safety bounds
        return max(-1.0, min(1.0, score))
    
    def _choose_best_action(
        self,
        state: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Choose the action with highest expected value."""
        best_action = candidates[0]
        best_score = -float("inf")
        
        for action in candidates:
            next_state, _ = self.simulator.predict_next_state(state, action)
            score = self._score_state(next_state)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    def _generate_reasoning(
        self,
        action: Dict[str, Any],
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
    ) -> str:
        """Generate human-readable reasoning for the action."""
        action_type = action.get("type", "unknown")
        risk_before = before_state.get("risk", 0.0)
        risk_after = after_state.get("risk", 0.0)
        
        if risk_after > risk_before:
            return f"{action_type}: accepting increased risk for potential reward"
        elif risk_after < risk_before:
            return f"{action_type}: reducing exposure, prioritizing safety"
        else:
            return f"{action_type}: maintaining current risk level"
    
    def pick_best_action(
        self,
        current_state: Dict[str, Any],
        available_actions: List[Dict[str, Any]],
        body_state: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        High-level interface: pick the best action using imagination.
        
        Generates scenarios, evaluates them, and returns the first
        action of the highest-valued scenario.
        """
        scenarios = self.generate_scenarios(current_state, available_actions, body_state)
        
        if not scenarios or not scenarios[0].steps:
            return available_actions[0] if available_actions else None
        
        # Return the first action of the best scenario
        return scenarios[0].steps[0].action
    
    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dict."""
        return {
            "config": {
                "max_lookahead_steps": self.config.max_lookahead_steps,
                "branching_factor": self.config.branching_factor,
                "uncertainty_decay": self.config.uncertainty_decay,
                "min_uncertainty": self.config.min_uncertainty,
                "value_weight_present": self.config.value_weight_present,
                "value_weight_future": self.config.value_weight_future,
            },
        }
