# Tinker API: Complete Reference Guide

> **Summary**: This document provides a comprehensive reference for the Tinker API, covering all training primitives (SFT, RL, RFT), API endpoints, data structures, and usage patterns. This reference will serve as the foundation for building a digital duplicate system that replicates Tinker's training capabilities for LoRA-based fine-tuning on custom infrastructure.

## Table of Contents

1. [Overview](#overview)
2. [Core API Primitives](#core-api-primitives)
3. [Training Client API](#training-client-api)
4. [Sampling Client API](#sampling-client-api)
5. [Service Client API](#service-client-api)
6. [Data Types and Structures](#data-types-and-structures)
7. [Training Modes](#training-modes)
8. [Loss Functions](#loss-functions)
9. [Complete Usage Examples](#complete-usage-examples)
10. [Architecture and Infrastructure](#architecture-and-infrastructure)

---

## Overview

### What is Tinker?

Tinker is a **distributed LLM fine-tuning API** developed by Thinking Machines Lab that abstracts away GPU infrastructure complexity while maintaining full control over training parameters. It enables:

- **LoRA (Low-Rank Adaptation) fine-tuning** on models up to 235B parameters
- **Multiple training paradigms**: Supervised Fine-Tuning (SFT), Reinforcement Learning (RL), Rejection Fine-Tuning (RFT)
- **Distributed training** across multiple GPUs without infrastructure management
- **Fine-grained control** over training loops, loss functions, and optimization

### Key Design Principles

1. **Low-level control**: Developers control the training loop, data, and loss functions
2. **Infrastructure abstraction**: Tinker handles GPU distribution, fault tolerance, and reliability
3. **Async-first**: All operations return futures for non-blocking execution
4. **LoRA-only** (currently): Full fine-tuning planned but not yet available
5. **CPU-side development**: Write Python scripts locally; Tinker manages GPU execution

### Relation to Other Systems

**How this relates to your digital duplicate**:
- **Tinker = Managed Service**: You send API requests; they handle distributed training
- **Your System = Self-Hosted**: You replicate Tinker's training logic locally with PyTorch + LoRA
- **Same Interface**: Your system will expose the same API primitives (forward_backward, sample, optim_step)
- **Kubernetes Deployment**: Your system will run on K8s with multiple training workers
- **LoRA Management**: Your system will manage multiple concurrent LoRAs on shared base models

---

## Core API Primitives

Tinker provides **4 core primitives** that form the building blocks of any training workflow:

### 1. `forward_backward`

**Purpose**: Compute gradients and accumulate them for a batch of data.

**Signature**:
```python
async def forward_backward(
    examples: List[tinker.Datum],
    loss_fn: str
) -> Future[ForwardBackwardResult]
```

**Parameters**:
- `examples`: List of `tinker.Datum` objects containing model inputs and loss function inputs
- `loss_fn`: Loss function identifier (e.g., `"cross_entropy"`, `"importance_sampling"`, `"ppo"`)

**Returns**: `ForwardBackwardResult` containing:
- `loss_fn_outputs`: Dictionary with computed values (logprobs, losses, etc.)

**Usage Pattern**:
```python
# SFT example
fwdbwd_future = training_client.forward_backward(
    processed_examples,
    "cross_entropy"
)
fwdbwd_result = await fwdbwd_future.result_async()
logprobs = fwdbwd_result.loss_fn_outputs[0]['logprobs'].to_torch()
```

**Key Insight**: Gradients are **accumulated** but not applied until `optim_step()` is called. This allows for:
- Gradient accumulation across multiple batches
- Computing gradients on different data before updating
- Implementing custom training loops with fine-grained control

---

### 2. `optim_step`

**Purpose**: Apply accumulated gradients to update model weights.

**Signature**:
```python
async def optim_step(
    params: tinker.AdamParams
) -> Future[OptimStepResult]
```

**Parameters**:
- `params`: Optimizer configuration with:
  - `learning_rate: float`
  - `beta1: float` (default: 0.9)
  - `beta2: float` (default: 0.95)
  - `eps: float` (default: 1e-8)
  - `weight_decay: float` (default: 0.0)

**Returns**: `OptimStepResult` (typically empty, just signals completion)

**Usage Pattern**:
```python
adam_params = tinker.AdamParams(
    learning_rate=1e-4,
    beta1=0.9,
    beta2=0.95,
    eps=1e-8
)
optim_future = training_client.optim_step(adam_params)
await optim_future.result_async()
```

**Key Insight**: After `optim_step()`, accumulated gradients are **cleared**. You must call `forward_backward()` again before the next `optim_step()`.

---

### 3. `sample`

**Purpose**: Generate token sequences from the model for evaluation, RL actions, or inference.

**Signature**:
```python
async def sample(
    prompt: tinker.ModelInput,
    sampling_params: tinker.SamplingParams,
    num_samples: int,
    include_prompt_logprobs: bool = False,
    topk_prompt_logprobs: int | None = None
) -> Future[SampleResponse]
```

**Parameters**:
- `prompt`: Input tokens via `tinker.ModelInput.from_ints(tokens)`
- `sampling_params`: Sampling configuration:
  - `max_tokens: int` - Maximum tokens to generate
  - `temperature: float` - Sampling temperature (0.0 = greedy)
  - `stop: List[str]` - Stop sequences
  - `top_p: float` (optional) - Nucleus sampling
  - `top_k: int` (optional) - Top-k sampling
- `num_samples`: Number of independent samples to generate
- `include_prompt_logprobs`: Compute logprobs for prompt tokens
- `topk_prompt_logprobs`: Return top-k alternative tokens per position

**Returns**: `SampleResponse` containing:
- `sequences`: List of `Sequence` objects with:
  - `tokens: List[int]`
  - `logprobs: List[float]`
- `prompt_logprobs`: (if requested) Logprobs for prompt tokens
- `topk_prompt_logprobs`: (if requested) Top-k alternatives

**Usage Pattern**:
```python
# RL sampling example
prompt = tinker.ModelInput.from_ints(
    tokenizer.encode("Question: What is 2+2?\nAnswer:")
)
params = tinker.SamplingParams(
    max_tokens=256,
    temperature=1.0,
    stop=["\n"]
)
result = await sampling_client.sample(
    prompt=prompt,
    sampling_params=params,
    num_samples=16  # Sample 16 rollouts
).result_async()

for seq in result.sequences:
    tokens = seq.tokens
    logprobs = seq.logprobs
```

**Key Insight**: Sampling is **stateless** - each call is independent. For RL, you typically sample multiple trajectories in parallel and compute rewards offline.

---

### 4. `save_state` / `load_state`

**Purpose**: Checkpoint model weights, optimizer state, and gradients.

**Signature**:
```python
# Save checkpoint
async def save_state(
    name: str
) -> Future[SaveStateResult]

# Create training client from checkpoint
async def create_training_client_from_state(
    state_path: str
) -> TrainingClient
```

**Parameters**:
- `name`: Checkpoint identifier (e.g., "checkpoint_batch_100")
- `state_path`: Path to saved checkpoint for loading

**Returns**:
- `SaveStateResult` containing path to saved checkpoint

**Usage Pattern**:
```python
# Saving
save_future = training_client.save_state(f"checkpoint_batch_{i_batch}")
save_result = await save_future.result_async()
checkpoint_path = save_result.path

# Loading
training_client = await service_client.create_training_client_from_state(
    checkpoint_path
)
```

**Key Insight**: Checkpoints are **full training state**, not just weights. This enables:
- Resuming training from interruptions
- Experiment checkpoints for later analysis
- Branching training runs from specific points

---

## Training Client API

The `TrainingClient` is used for training operations (forward/backward passes and optimization).

### Creating a Training Client

```python
# From scratch (new LoRA)
training_client = await service_client.create_lora_training_client_async(
    model_name="meta-llama/Llama-3.1-8B",
    rank=32  # LoRA rank
)

# From checkpoint
training_client = await service_client.create_training_client_from_state_async(
    state_path="/path/to/checkpoint"
)
```

### Key Methods

#### `forward_backward_async`
```python
async def forward_backward_async(
    examples: List[tinker.Datum],
    loss_fn: str
) -> Future[ForwardBackwardResult]
```

#### `optim_step_async`
```python
async def optim_step_async(
    params: tinker.AdamParams
) -> Future[OptimStepResult]
```

#### `save_state_async`
```python
async def save_state_async(
    name: str
) -> Future[SaveStateResult]
```

#### `get_tokenizer`
```python
def get_tokenizer() -> Tokenizer
```
Returns tokenizer for the model with `.encode()` and `.decode()` methods.

#### `save_weights_and_get_sampling_client`
```python
async def save_weights_and_get_sampling_client(
    name: str
) -> SamplingClient
```
Saves current weights and creates a sampling client for inference/evaluation.

---

## Sampling Client API

The `SamplingClient` is used for inference and sampling operations (no gradient computation).

### Creating a Sampling Client

```python
# From training client
sampling_client = await training_client.save_weights_and_get_sampling_client(
    name="model_v1"
)

# Directly from service client
sampling_client = await service_client.create_sampling_client_async(
    model_name="meta-llama/Llama-3.1-8B"
)
```

### Key Methods

#### `sample`
```python
async def sample(
    prompt: tinker.ModelInput,
    sampling_params: tinker.SamplingParams,
    num_samples: int,
    include_prompt_logprobs: bool = False,
    topk_prompt_logprobs: int | None = None
) -> Future[SampleResponse]
```

#### `compute_logprobs`
```python
async def compute_logprobs(
    prompt: tinker.ModelInput
) -> Future[ComputeLogprobsResponse]
```
Helper method equivalent to `sample()` with `max_tokens=1` and `include_prompt_logprobs=True`.

---

## Service Client API

The `ServiceClient` is the entry point for creating training and sampling clients.

### Creating a Service Client

```python
service_client = tinker.ServiceClient(
    base_url=None,  # Uses default Tinker API endpoint
    api_key=None    # Uses TINKER_API_KEY env var
)
```

### Key Methods

#### `create_lora_training_client_async`
```python
async def create_lora_training_client_async(
    model_name: str,
    rank: int = 32
) -> TrainingClient
```

#### `create_training_client_from_state_async`
```python
async def create_training_client_from_state_async(
    state_path: str
) -> TrainingClient
```

#### `create_sampling_client_async`
```python
async def create_sampling_client_async(
    model_name: str
) -> SamplingClient
```

---

## Data Types and Structures

### `tinker.Datum`

Represents a single training example.

```python
@dataclass
class Datum:
    model_input: ModelInput
    loss_fn_inputs: Dict[str, TensorData]
```

**Fields**:
- `model_input`: Input tokens to the model
- `loss_fn_inputs`: Dictionary of tensors passed to the loss function
  - For SFT: `{"target_tokens": TensorData}`
  - For RL: `{"target_tokens": TensorData, "logprobs": TensorData, "advantages": TensorData, "mask": TensorData}`

**Creating a Datum (SFT)**:
```python
datum = tinker.Datum(
    model_input=tinker.ModelInput.from_ints(input_tokens),
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens))
    }
)
```

**Creating a Datum (RL)**:
```python
datum = tinker.Datum(
    model_input=tinker.ModelInput.from_ints(input_tokens),
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
        "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs)),
        "advantages": TensorData.from_torch(torch.tensor(advantages)),
        "mask": TensorData.from_torch(torch.tensor(mask)),  # 0 for obs, 1 for action
    }
)
```

---

### `tinker.ModelInput`

Represents input tokens to the model.

```python
@staticmethod
def from_ints(tokens: List[int]) -> ModelInput

@staticmethod
def from_chunks(chunks: List[Chunk]) -> ModelInput

@staticmethod
def empty() -> ModelInput
```

**Properties**:
- `length: int` - Total number of tokens
- `chunks: List[Chunk]` - Structured representation of input

---

### `tinker.SamplingParams`

Configuration for sampling operations.

```python
@dataclass
class SamplingParams:
    max_tokens: int
    temperature: float = 1.0
    stop: List[str] = field(default_factory=list)
    top_p: float | None = None
    top_k: int | None = None
```

---

### `tinker.AdamParams`

Configuration for Adam optimizer.

```python
@dataclass
class AdamParams:
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
```

---

### `TensorData`

Wrapper for passing PyTorch tensors to Tinker.

```python
@staticmethod
def from_torch(tensor: torch.Tensor) -> TensorData

def to_torch() -> torch.Tensor
```

---

## Training Modes

### 1. Supervised Fine-Tuning (SFT)

**Purpose**: Train the model on input-output pairs with a standard cross-entropy loss.

**Loss Function**: `"cross_entropy"`

**Training Loop**:
```python
# Prepare data
for batch in dataset:
    datums = []
    for example in batch:
        input_tokens = tokenizer.encode(example.input)
        target_tokens = tokenizer.encode(example.output)

        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(input_tokens),
            loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor(target_tokens))
            }
        )
        datums.append(datum)

    # Forward-backward
    fwd_bwd_future = training_client.forward_backward_async(datums, "cross_entropy")
    await fwd_bwd_future.result_async()

    # Optimizer step
    optim_future = training_client.optim_step_async(adam_params)
    await optim_future.result_async()
```

**Use Cases**:
- Chat model fine-tuning
- Instruction following
- Task-specific adaptation

---

### 2. Reinforcement Learning (RL)

**Purpose**: Train the model to maximize rewards through policy gradient methods.

**Loss Functions**:
- `"importance_sampling"` - Standard policy gradient with importance sampling
- `"ppo"` - Proximal Policy Optimization

**Training Loop**:
```python
# 1. Sample trajectories
sampling_client = await training_client.save_weights_and_get_sampling_client("policy")

trajectories = []
for prompt in batch_prompts:
    model_input = tinker.ModelInput.from_ints(tokenizer.encode(prompt))
    result = await sampling_client.sample(
        prompt=model_input,
        sampling_params=tinker.SamplingParams(max_tokens=256, temperature=1.0),
        num_samples=16
    ).result_async()

    for seq in result.sequences:
        trajectories.append({
            "tokens": seq.tokens,
            "logprobs": seq.logprobs,
            "reward": compute_reward(seq.tokens)  # Your reward function
        })

# 2. Compute advantages (group-centered)
rewards = [traj["reward"] for traj in trajectories]
mean_reward = sum(rewards) / len(rewards)
advantages = [r - mean_reward for r in rewards]

# 3. Create training data
datums = []
for traj, advantage in zip(trajectories, advantages):
    input_tokens = traj["tokens"][:-1]
    target_tokens = traj["tokens"][1:]
    sampled_logprobs = traj["logprobs"][1:]

    # Mask: 0 for observation, 1 for action tokens
    mask = create_mask(input_tokens)  # Your masking logic

    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
            "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs)),
            "advantages": TensorData.from_torch(torch.tensor([advantage] * len(target_tokens))),
            "mask": TensorData.from_torch(torch.tensor(mask)),
        }
    )
    datums.append(datum)

# 4. Train
fwd_bwd_future = training_client.forward_backward_async(datums, "importance_sampling")
await fwd_bwd_future.result_async()

optim_future = training_client.optim_step_async(adam_params)
await optim_future.result_async()
```

**Use Cases**:
- Math reasoning
- Tool use optimization
- Multi-agent training
- Reward model-based training

---

### 3. Rejection Fine-Tuning (RFT) / Preference Learning

**Purpose**: Train models using preference data (chosen vs. rejected completions).

**Approaches**:
1. **Binary rewards**: Assign reward=1 to chosen, reward=0 to rejected
2. **Reward model**: Use a learned reward model to score completions
3. **DPO-style**: Implement preference optimization via custom loss

**Training Loop (Binary Rewards)**:
```python
# Sample both chosen and rejected completions
for preference_pair in dataset:
    prompt = preference_pair["prompt"]
    chosen = preference_pair["chosen"]
    rejected = preference_pair["rejected"]

    # Create trajectories for both
    chosen_datum = create_rl_datum(
        prompt + chosen,
        advantage=1.0,  # Positive reward
        mask=create_mask(prompt, chosen)
    )

    rejected_datum = create_rl_datum(
        prompt + rejected,
        advantage=-1.0,  # Negative reward
        mask=create_mask(prompt, rejected)
    )

    datums.extend([chosen_datum, rejected_datum])

# Train
fwd_bwd_future = training_client.forward_backward_async(datums, "importance_sampling")
await fwd_bwd_future.result_async()

optim_future = training_client.optim_step_async(adam_params)
await optim_future.result_async()
```

**Use Cases**:
- Preference learning (RLHF)
- Safety alignment
- Style transfer

---

## Loss Functions

### `"cross_entropy"`

**Purpose**: Standard supervised learning loss.

**Formula**: `-log P(target | input)`

**Required inputs**:
- `target_tokens`: Ground truth tokens

**Use with**: SFT, language modeling

---

### `"importance_sampling"`

**Purpose**: Policy gradient with importance sampling for RL.

**Formula**: `-advantages * log P(action | state)`

**Required inputs**:
- `target_tokens`: Action tokens
- `logprobs`: Log probabilities from the sampling policy
- `advantages`: Computed advantages (reward - baseline)
- `mask`: Binary mask (0 for state, 1 for action tokens)

**Use with**: RL, GRPO (group-relative policy optimization)

---

### `"ppo"`

**Purpose**: Proximal Policy Optimization with clipped objective.

**Formula**: `clip(ratio, 1-ε, 1+ε) * advantages` where `ratio = P_new / P_old`

**Required inputs**:
- `target_tokens`: Action tokens
- `logprobs`: Log probabilities from the old policy
- `advantages`: Computed advantages
- `mask`: Binary mask

**Use with**: RL with stricter policy updates

---

## Complete Usage Examples

### Example 1: Supervised Fine-Tuning

```python
import asyncio
import tinker
import torch
from tinker import TensorData

async def train_sft():
    # 1. Setup
    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        model_name="meta-llama/Llama-3.1-8B",
        rank=32
    )
    tokenizer = training_client.get_tokenizer()

    # 2. Prepare data
    examples = [
        {"input": "Translate to French: Hello", "output": "Bonjour"},
        {"input": "Translate to French: Goodbye", "output": "Au revoir"},
    ]

    # 3. Training loop
    adam_params = tinker.AdamParams(learning_rate=2e-4)

    for epoch in range(3):
        datums = []
        for ex in examples:
            # Tokenize
            full_text = f"{ex['input']}\n{ex['output']}"
            tokens = tokenizer.encode(full_text)
            input_tokens = tokens[:-1]
            target_tokens = tokens[1:]

            # Create datum
            datum = tinker.Datum(
                model_input=tinker.ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(target_tokens))
                }
            )
            datums.append(datum)

        # Forward-backward
        fwd_bwd = await training_client.forward_backward_async(datums, "cross_entropy")
        result = await fwd_bwd.result_async()

        # Optimizer step
        optim = await training_client.optim_step_async(adam_params)
        await optim.result_async()

        print(f"Epoch {epoch} complete")

    # 4. Save checkpoint
    save_result = await training_client.save_state_async("final_model")
    print(f"Model saved to: {save_result.path}")

asyncio.run(train_sft())
```

---

### Example 2: RL Training (Math Reasoning)

```python
import asyncio
import tinker
import torch
from tinker import TensorData

def compute_reward(generated_text: str, correct_answer: str) -> float:
    """Check if answer is correct."""
    # Extract answer from text (simplified)
    if correct_answer in generated_text:
        return 1.0
    return 0.0

async def train_rl():
    # 1. Setup
    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        model_name="meta-llama/Llama-3.1-8B",
        rank=32
    )
    tokenizer = training_client.get_tokenizer()

    # 2. Math problems
    problems = [
        {"question": "What is 2+2?", "answer": "4"},
        {"question": "What is 5*3?", "answer": "15"},
    ]

    # 3. Training loop
    adam_params = tinker.AdamParams(learning_rate=4e-5)

    for iteration in range(100):
        # Create sampling client
        sampling_client = await training_client.save_weights_and_get_sampling_client(
            f"policy_iter_{iteration}"
        )

        # Sample trajectories
        all_trajectories = []
        all_rewards = []

        for problem in problems:
            prompt = f"Q: {problem['question']}\nA:"
            prompt_tokens = tokenizer.encode(prompt)
            model_input = tinker.ModelInput.from_ints(prompt_tokens)

            # Sample 16 rollouts per problem (group size)
            sample_result = await sampling_client.sample(
                prompt=model_input,
                sampling_params=tinker.SamplingParams(
                    max_tokens=256,
                    temperature=1.0,
                    stop=["\n"]
                ),
                num_samples=16
            ).result_async()

            group_rewards = []
            for seq in sample_result.sequences:
                generated_text = tokenizer.decode(seq.tokens)
                reward = compute_reward(generated_text, problem["answer"])
                group_rewards.append(reward)

                all_trajectories.append({
                    "prompt_tokens": prompt_tokens,
                    "action_tokens": seq.tokens,
                    "logprobs": seq.logprobs,
                })

            all_rewards.extend(group_rewards)

        # Compute advantages (group-centered GRPO)
        # For simplicity, center across all trajectories
        mean_reward = sum(all_rewards) / len(all_rewards)
        advantages = [r - mean_reward for r in all_rewards]

        # Create training data
        datums = []
        for traj, advantage in zip(all_trajectories, advantages):
            # Combine prompt + action
            full_tokens = traj["prompt_tokens"] + traj["action_tokens"]
            input_tokens = full_tokens[:-1]
            target_tokens = full_tokens[1:]

            # Logprobs: 0 for prompt, actual for action
            prompt_len = len(traj["prompt_tokens"])
            logprobs = [0.0] * (prompt_len - 1) + traj["logprobs"]

            # Mask: 0 for prompt, 1 for action
            mask = [0.0] * (prompt_len - 1) + [1.0] * len(traj["action_tokens"])

            # Advantages: broadcast to all tokens
            advantage_vec = [advantage] * len(target_tokens)

            datum = tinker.Datum(
                model_input=tinker.ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                    "logprobs": TensorData.from_torch(torch.tensor(logprobs)),
                    "advantages": TensorData.from_torch(torch.tensor(advantage_vec)),
                    "mask": TensorData.from_torch(torch.tensor(mask)),
                }
            )
            datums.append(datum)

        # Train
        fwd_bwd = await training_client.forward_backward_async(datums, "importance_sampling")
        await fwd_bwd.result_async()

        optim = await training_client.optim_step_async(adam_params)
        await optim.result_async()

        print(f"Iteration {iteration}: Mean reward = {mean_reward:.3f}")

    # Save final model
    await training_client.save_state_async("rl_trained_model")

asyncio.run(train_rl())
```

---

## Architecture and Infrastructure

### Tinker's Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     User's Python Script (CPU)                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  • Define training loop                                 │  │
│  │  • Create datums                                        │  │
│  │  │  Call forward_backward(), optim_step(), sample()     │  │
│  └────────────┬───────────────────────────────────────────┘  │
└───────────────┼──────────────────────────────────────────────┘
                │ API Requests (Async)
                ▼
┌──────────────────────────────────────────────────────────────┐
│                      Tinker API Service                       │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  • Queue management                                     │  │
│  │  • Load balancing                                       │  │
│  │  • Fault tolerance                                      │  │
│  │  • State management                                     │  │
│  └────────────┬───────────────────────────────────────────┘  │
└───────────────┼──────────────────────────────────────────────┘
                │ Distributes to GPU Workers
                ▼
┌──────────────────────────────────────────────────────────────┐
│                     GPU Cluster (Multi-Node)                  │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐ │
│  │  GPU Worker 1  │  │  GPU Worker 2  │  │  GPU Worker N  │ │
│  │  • Model shard │  │  • Model shard │  │  • Model shard │ │
│  │  • LoRA params │  │  • LoRA params │  │  • LoRA params │ │
│  │  • Fwd/Bwd     │  │  • Fwd/Bwd     │  │  • Fwd/Bwd     │ │
│  └────────────────┘  └────────────────┘  └────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

**Key Abstractions**:
1. **Client-side**: Python scripts with full control
2. **API Layer**: Request queueing, scheduling, fault tolerance
3. **GPU Workers**: Distributed model execution with LoRA

---

### Your Digital Duplicate Architecture (Self-Hosted)

```
┌──────────────────────────────────────────────────────────────┐
│                User's Python Script (External Client)         │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  • Same API interface as Tinker                         │  │
│  │  • Call forward_backward(), optim_step(), sample()      │  │
│  └────────────┬───────────────────────────────────────────┘  │
└───────────────┼──────────────────────────────────────────────┘
                │ HTTP/gRPC Requests
                ▼
┌──────────────────────────────────────────────────────────────┐
│              Your API Service (Kubernetes)                    │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  API Server (FastAPI/gRPC)                              │  │
│  │  • Client management                                    │  │
│  │  • LoRA multiplexing                                    │  │
│  │  • Request routing                                      │  │
│  │  • State management                                     │  │
│  └────────────┬───────────────────────────────────────────┘  │
└───────────────┼──────────────────────────────────────────────┘
                │
                ▼
┌──────────────────────────────────────────────────────────────┐
│            Training Cycle Manager (Kubernetes)                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  • Manages training workers                             │  │
│  │  • LoRA lifecycle (create, train, checkpoint)           │  │
│  │  • Multi-client isolation                               │  │
│  │  • Checkpoint storage (S3/NFS)                          │  │
│  └────────────┬───────────────────────────────────────────┘  │
└───────────────┼──────────────────────────────────────────────┘
                │ Dispatches to Workers
                ▼
┌──────────────────────────────────────────────────────────────┐
│         Training Workers (Kubernetes Pods + GPUs)             │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │  Worker Pod 1    │  │  Worker Pod 2    │  ...             │
│  │  • Base Model    │  │  • Base Model    │                  │
│  │  • LoRA A        │  │  • LoRA B        │                  │
│  │  • PyTorch       │  │  • PyTorch       │                  │
│  │  • Forward/Bwd   │  │  • Forward/Bwd   │                  │
│  └──────────────────┘  └──────────────────┘                  │
└──────────────────────────────────────────────────────────────┘
```

**Key Components**:
1. **API Server**: Tinker-compatible REST/gRPC endpoints
2. **Training Cycle Manager**: Orchestrates LoRA training lifecycles
3. **Worker Pods**: PyTorch + LoRA on GPU nodes
4. **State Storage**: Checkpoints, LoRA weights, optimizer state

---

## Summary

This document provides the complete API reference for Tinker:

### Core Primitives
- `forward_backward`: Compute and accumulate gradients
- `optim_step`: Apply gradients to update weights
- `sample`: Generate token sequences
- `save_state`/`load_state`: Checkpoint management

### Training Modes
- **SFT**: Cross-entropy loss on input-output pairs
- **RL**: Policy gradients with importance sampling or PPO
- **RFT**: Preference learning with binary rewards or reward models

### Key Insights for Your Digital Duplicate
1. **API Compatibility**: Expose the same 4 primitives
2. **LoRA Management**: Support multiple concurrent LoRAs on shared base models
3. **Training Cycles**: Implement the same training loop patterns
4. **Kubernetes**: Deploy workers as pods with GPU affinity
5. **State Management**: Checkpoint LoRA adapters and optimizer state

**Next Steps**: Use this reference to design your system's architecture and implement the core training cycle manager.
