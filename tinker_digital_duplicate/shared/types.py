"""
Core data types for Tinker Digital Duplicate.

This module defines all the data structures used across the system,
matching Tinker's API interface while providing a clean internal representation.

Relation to Tinker API:
- These types mirror Tinker's client-facing types
- Serialization/deserialization happens at the API boundary
- Workers use these types internally for type safety
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from enum import Enum
import torch


# ============================================================================
# Model Input/Output Types
# ============================================================================

@dataclass
class Chunk:
    """
    A chunk represents a contiguous sequence of tokens with metadata.

    In Tinker, ModelInput can be composed of multiple chunks to support
    structured prompts (e.g., system message + user message + assistant prefix).
    """
    tokens: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tokens)


@dataclass
class ModelInput:
    """
    Input to the model, composed of token chunks.

    Examples:
    - Simple: ModelInput.from_ints([1, 2, 3, 4])
    - Structured: ModelInput.from_chunks([system_chunk, user_chunk])

    Relation to Tinker:
    - Tinker's ModelInput has similar structure
    - Supports both flat token lists and chunked representations
    """
    chunks: List[Chunk]

    @staticmethod
    def from_ints(tokens: List[int]) -> "ModelInput":
        """Create ModelInput from a flat list of tokens."""
        return ModelInput(chunks=[Chunk(tokens=tokens)])

    @staticmethod
    def from_chunks(chunks: List[Chunk]) -> "ModelInput":
        """Create ModelInput from pre-structured chunks."""
        return ModelInput(chunks=chunks)

    @staticmethod
    def empty() -> "ModelInput":
        """Create an empty ModelInput."""
        return ModelInput(chunks=[])

    def to_ints(self) -> List[int]:
        """Flatten all chunks into a single token list."""
        return [token for chunk in self.chunks for token in chunk.tokens]

    @property
    def length(self) -> int:
        """Total number of tokens across all chunks."""
        return sum(len(chunk) for chunk in self.chunks)

    def __len__(self) -> int:
        return self.length


@dataclass
class TensorData:
    """
    Wrapper for PyTorch tensors to facilitate serialization.

    Relation to Tinker:
    - Tinker uses TensorData for passing tensors in API requests
    - Supports conversion to/from PyTorch tensors
    - Enables JSON serialization via .tolist()
    """
    data: torch.Tensor
    dtype: str
    shape: Tuple[int, ...]

    @staticmethod
    def from_torch(tensor: torch.Tensor) -> "TensorData":
        """Create TensorData from PyTorch tensor."""
        return TensorData(
            data=tensor.cpu(),
            dtype=str(tensor.dtype),
            shape=tuple(tensor.shape)
        )

    def to_torch(self) -> torch.Tensor:
        """Convert back to PyTorch tensor."""
        return self.data

    def to_list(self) -> List:
        """Convert to Python list for serialization."""
        return self.data.tolist()


@dataclass
class Datum:
    """
    A single training example.

    Structure:
    - model_input: The input tokens to the model
    - loss_fn_inputs: Dictionary of inputs to the loss function

    Loss Function Inputs:
    - SFT: {"target_tokens": TensorData}
    - RL: {"target_tokens": TensorData, "logprobs": TensorData,
           "advantages": TensorData, "mask": TensorData}

    Relation to Tinker:
    - Exact match to Tinker's Datum structure
    - Flexible loss_fn_inputs support different training modes
    """
    model_input: ModelInput
    loss_fn_inputs: Dict[str, TensorData]


# ============================================================================
# Sampling Types
# ============================================================================

@dataclass
class SamplingParams:
    """
    Parameters for text generation.

    Relation to Tinker:
    - Matches Tinker's SamplingParams exactly
    - Controls generation behavior (temperature, top_p, etc.)
    """
    max_tokens: int
    temperature: float = 1.0
    stop: List[str] = field(default_factory=list)
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: float = 1.0


@dataclass
class Sequence:
    """
    A generated sequence with tokens and log probabilities.

    Relation to Tinker:
    - Matches Tinker's Sequence structure
    - Contains both tokens and their log probabilities
    """
    tokens: List[int]
    logprobs: List[float]


@dataclass
class SampleResponse:
    """
    Response from sampling operation.

    Relation to Tinker:
    - Matches Tinker's SampleResponse
    - Contains all generated sequences
    """
    sequences: List[Sequence]
    prompt_logprobs: Optional[List[float]] = None
    topk_prompt_logprobs: Optional[List[Dict[int, float]]] = None


# ============================================================================
# Optimizer Types
# ============================================================================

@dataclass
class AdamParams:
    """
    Parameters for Adam optimizer.

    Relation to Tinker:
    - Matches Tinker's AdamParams exactly
    - Passed to optim_step() to configure optimizer
    """
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0


# ============================================================================
# Training Result Types
# ============================================================================

@dataclass
class ForwardBackwardResult:
    """
    Result of forward-backward pass.

    Contains outputs from the loss function for each datum in the batch.

    Relation to Tinker:
    - Matches Tinker's ForwardBackwardResult
    - loss_fn_outputs contains computed values (logprobs, losses, etc.)
    """
    loss_fn_outputs: List[Dict[str, Any]]


@dataclass
class OptimStepResult:
    """
    Result of optimizer step.

    Relation to Tinker:
    - Matches Tinker's OptimStepResult
    - Simple status indicator
    """
    status: str = "ok"


@dataclass
class SaveStateResult:
    """
    Result of saving checkpoint.

    Relation to Tinker:
    - Matches Tinker's SaveStateResult
    - Returns path to saved checkpoint
    """
    checkpoint_path: str


# ============================================================================
# Internal Training State Types
# ============================================================================

@dataclass
class LoRAConfig:
    """
    Configuration for LoRA adapter.

    Parameters:
    - rank: LoRA rank (r)
    - alpha: LoRA scaling factor (typically 2*rank)
    - dropout: Dropout probability for LoRA layers
    - target_modules: Which modules to apply LoRA to

    Relation to System:
    - Internal configuration for PEFT LoRA
    - Not exposed in Tinker API (abstracted away)
    """
    rank: int
    alpha: int
    dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj"
    ])
    bias: str = "none"


@dataclass
class LoRAState:
    """
    Complete state of a LoRA adapter.

    Contains:
    - LoRA parameters (state_dict)
    - Optimizer state
    - Gradient accumulators (for gradient accumulation)
    - Metadata

    Relation to System:
    - Used internally for checkpointing
    - Maps to checkpoint files in storage
    """
    session_id: str
    client_id: str
    model_name: str
    lora_config: LoRAConfig
    lora_parameters: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    gradient_accumulators: Dict[str, torch.Tensor]
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class TrainingSession:
    """
    Represents one client's training session.

    Tracks:
    - Session and client IDs
    - Model configuration
    - Worker assignment
    - Checkpoint path
    - Access timestamps

    Relation to System:
    - Core abstraction for multi-client isolation
    - Managed by TrainingSessionManager
    - Maps client requests to worker execution
    """
    session_id: str
    client_id: str
    model_name: str
    lora_rank: int
    lora_state_path: Optional[str] = None  # Path to checkpoint
    worker_id: Optional[int] = None  # Which worker has this LoRA
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    status: str = "created"  # created, active, checkpointed, evicted


# ============================================================================
# Loss Function Types
# ============================================================================

class LossFn(str, Enum):
    """
    Supported loss functions.

    Relation to Tinker:
    - Matches Tinker's loss function identifiers
    - Used in forward_backward() calls
    """
    CROSS_ENTROPY = "cross_entropy"
    IMPORTANCE_SAMPLING = "importance_sampling"
    PPO = "ppo"


# ============================================================================
# Environment Types (for RL)
# ============================================================================

@dataclass
class StopCondition:
    """
    Defines when generation should stop.

    Used in RL environments to specify stop sequences.
    """
    stop_sequences: List[str] = field(default_factory=list)
    max_tokens: Optional[int] = None


@dataclass
class TokensWithLogprobs:
    """
    Tokens along with their log probabilities.

    Used in RL trajectories to track action log probabilities.
    """
    tokens: List[int]
    logprobs: List[float]


@dataclass
class StepResult:
    """
    Result of environment step in RL.

    Contains:
    - reward: Immediate reward from this step
    - episode_done: Whether episode is complete
    - next_observation: Next state
    - metrics: Additional metrics for logging
    """
    reward: float
    episode_done: bool
    next_observation: ModelInput
    next_stop_condition: StopCondition
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class Transition:
    """
    Single transition in RL trajectory.

    Represents: (state, action, reward, done)
    """
    ob: ModelInput  # Observation (state)
    ac: TokensWithLogprobs  # Action with log probabilities
    reward: float
    episode_done: bool
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class Trajectory:
    """
    Complete trajectory from one episode.

    Contains sequence of transitions plus final observation.
    """
    transitions: List[Transition]
    final_ob: ModelInput


@dataclass
class TrajectoryGroup:
    """
    Group of trajectories for GRPO (Group-Relative Policy Optimization).

    Contains:
    - trajectories: List of trajectories in the group
    - final_rewards: Group-level rewards
    - metrics: Group-level metrics
    """
    trajectories_G: List[Trajectory]
    final_rewards_G: List[float]
    metrics_G: List[Dict[str, float]]

    def get_total_rewards(self) -> List[float]:
        """Compute total reward for each trajectory."""
        return [
            sum(transition.reward for transition in trajectory.transitions) + final_reward
            for trajectory, final_reward in zip(self.trajectories_G, self.final_rewards_G)
        ]


# ============================================================================
# Utility Functions
# ============================================================================

def serialize_model_input(model_input: ModelInput) -> Dict[str, Any]:
    """Serialize ModelInput for API transmission."""
    return {
        "chunks": [
            {"tokens": chunk.tokens, "metadata": chunk.metadata}
            for chunk in model_input.chunks
        ]
    }


def deserialize_model_input(data: Dict[str, Any]) -> ModelInput:
    """Deserialize ModelInput from API data."""
    chunks = [
        Chunk(tokens=chunk_data["tokens"], metadata=chunk_data.get("metadata", {}))
        for chunk_data in data["chunks"]
    ]
    return ModelInput(chunks=chunks)


def serialize_datum(datum: Datum) -> Dict[str, Any]:
    """Serialize Datum for API transmission."""
    return {
        "model_input": serialize_model_input(datum.model_input),
        "loss_fn_inputs": {
            key: value.to_list() if isinstance(value, TensorData) else value
            for key, value in datum.loss_fn_inputs.items()
        }
    }


def deserialize_datum(data: Dict[str, Any]) -> Datum:
    """Deserialize Datum from API data."""
    return Datum(
        model_input=deserialize_model_input(data["model_input"]),
        loss_fn_inputs={
            key: TensorData.from_torch(torch.tensor(value))
            for key, value in data["loss_fn_inputs"].items()
        }
    )


# ============================================================================
# Summary of Relations
# ============================================================================

"""
Relation to Tinker API:
======================
This module provides types that exactly match Tinker's API surface:

1. **Client-Facing Types** (API-compatible):
   - ModelInput, Datum, SamplingParams, AdamParams
   - SampleResponse, ForwardBackwardResult, OptimStepResult, SaveStateResult
   - These types are serialized/deserialized at the API boundary

2. **Internal Types** (System-specific):
   - LoRAConfig, LoRAState, TrainingSession
   - These types manage system state internally

3. **RL Types** (From tinker-cookbook):
   - Trajectory, TrajectoryGroup, StepResult, Transition
   - These types replicate the RL abstractions from tinker-cookbook

Relation to System Architecture:
================================
- API Server: Uses client-facing types for request/response
- Training Worker: Uses all types internally for execution
- Training Session Manager: Uses TrainingSession for state tracking
- Storage: Serializes/deserializes LoRAState for checkpoints

This module serves as the single source of truth for all data structures
used across the system.
"""
