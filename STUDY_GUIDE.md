```plaintext
# Tinker Digital Duplicate: Complete Study Guide

> **Purpose**: This guide helps you understand the Tinker API, how training cycles work in RL/SFT, and how this digital duplicate replicates Tinker's functionality for self-hosted LoRA training on Kubernetes.

## Table of Contents

1. [Introduction: What is Tinker?](#introduction-what-is-tinker)
2. [Core Concepts](#core-concepts)
3. [Training Paradigms Explained](#training-paradigms-explained)
4. [API Primitives Deep Dive](#api-primitives-deep-dive)
5. [Training Cycle Walkthrough](#training-cycle-walkthrough)
6. [LoRA Architecture](#lora-architecture)
7. [System Architecture](#system-architecture)
8. [Implementation Components](#implementation-components)
9. [Kubernetes Deployment](#kubernetes-deployment)
10. [Learning Path](#learning-path)

---

## 1. Introduction: What is Tinker?

### What Problem Does Tinker Solve?

**Problem**: Training LLMs requires:
- Expensive GPU infrastructure
- Distributed training expertise
- Fault tolerance & reliability
- Complex frameworks (DeepSpeed, FSDP, etc.)

**Tinker's Solution**: A managed API that:
1. **Abstracts infrastructure**: You don't manage GPUs, just send API requests
2. **Exposes low-level control**: Full control over training loop, loss, data
3. **Supports LoRA**: Efficient fine-tuning without full model updates
4. **Handles distribution**: Automatically distributes across multiple GPUs

### How Tinker Works

```
┌────────────────────────────┐
│  Your Python Script (CPU)  │
│  • Define training loop    │
│  • Prepare data            │
│  • Call API primitives     │
└────────────┬───────────────┘
             │ API Requests
             ▼
┌────────────────────────────┐
│  Tinker Service            │
│  • Queue management        │
│  • GPU orchestration       │
│  • Fault tolerance         │
└────────────┬───────────────┘
             │ Distributed Execution
             ▼
┌────────────────────────────┐
│  GPU Cluster               │
│  • Model sharding          │
│  • LoRA adapters           │
│  • Forward/backward        │
└────────────────────────────┘
```

### Your Digital Duplicate

**Goal**: Replicate Tinker's API and training capabilities on your own infrastructure.

**Why?**
- Self-hosted: No external dependencies
- Cost control: Use your own GPUs
- Customization: Modify as needed
- Learning: Understand distributed training internals

---

## 2. Core Concepts

### 2.1 LoRA (Low-Rank Adaptation)

**What is LoRA?**

LoRA fine-tunes LLMs by:
1. Freezing original model weights
2. Adding small "adapter" matrices
3. Training only the adapters

**Why LoRA?**
- **Efficient**: Train 0.1% of parameters (vs. 100% for full fine-tuning)
- **Fast**: Smaller optimizer state, less memory
- **Quality**: Same performance as full fine-tuning for many tasks

**LoRA Math:**

Original forward pass:
```
h = W * x    where W is [d_out x d_in]
```

LoRA forward pass:
```
h = W * x + (B * A) * x

where:
- W: Original frozen weights [d_out x d_in]
- A: LoRA down-projection [r x d_in]  (trainable)
- B: LoRA up-projection [d_out x r]   (trainable)
- r: LoRA rank (typically 8-64)
```

**LoRA Example:**

```python
# Original model
W = torch.randn(4096, 4096)  # 16M parameters

# LoRA adapters (rank=32)
A = torch.randn(32, 4096)    # 131k parameters
B = torch.randn(4096, 32)    # 131k parameters
# Total: 262k parameters (1.6% of original)

# Forward pass
x = torch.randn(4096)
h_original = W @ x
h_lora = W @ x + B @ (A @ x)
```

### 2.2 Training Paradigms

#### Supervised Fine-Tuning (SFT)

**Goal**: Learn input → output mapping

**Data**: (input, output) pairs
```
Input: "Translate to French: Hello"
Output: "Bonjour"
```

**Loss**: Cross-entropy
```
loss = -log P(output | input)
```

**Use cases**: Chat models, instruction following, task-specific adaptation

---

#### Reinforcement Learning (RL)

**Goal**: Maximize rewards

**Process**:
1. Sample trajectories (state → action → reward)
2. Compute advantages (reward - baseline)
3. Update policy to increase probability of high-reward actions

**Loss**: Policy gradient (importance sampling or PPO)
```
loss = -advantages * log P(action | state)
```

**Use cases**: Math reasoning, tool use, multi-agent, RLHF

---

#### Rejection Fine-Tuning (RFT) / Preference Learning

**Goal**: Learn from preferences (chosen vs. rejected)

**Data**: (prompt, chosen, rejected) triples
```
Prompt: "Explain quantum computing"
Chosen: [helpful, accurate response]
Rejected: [unhelpful or inaccurate response]
```

**Approaches**:
1. Binary rewards (RL with +1 for chosen, -1 for rejected)
2. Reward model (train separate model to score completions)
3. DPO (direct preference optimization)

**Use cases**: RLHF, safety alignment, style transfer

---

### 2.3 Training Cycle

**General Training Loop:**

```python
for iteration in range(num_iterations):
    # 1. Sample/Prepare Data
    if mode == "RL":
        trajectories = sample_from_policy()
        rewards = compute_rewards(trajectories)
        datums = trajectories_to_datums(trajectories, rewards)
    else:  # SFT
        datums = get_next_batch()

    # 2. Forward-Backward (accumulate gradients)
    forward_backward(datums, loss_fn="cross_entropy")  # or "importance_sampling"

    # 3. Optimizer Step (apply gradients)
    optim_step(adam_params)

    # 4. Checkpoint (periodically)
    if iteration % save_every == 0:
        save_state(f"checkpoint_{iteration}")
```

---

## 3. Training Paradigms Explained

### 3.1 Supervised Fine-Tuning (SFT)

#### Overview

Train model on input-output pairs using standard cross-entropy loss.

#### Data Format

```python
@dataclass
class SFTExample:
    input_text: str
    output_text: str

# Example
example = SFTExample(
    input_text="Translate to French: Hello",
    output_text="Bonjour"
)
```

#### Creating Datum for SFT

```python
# Tokenize
full_text = f"{example.input_text}\n{example.output_text}"
tokens = tokenizer.encode(full_text)

# Split into input/target (shifted by 1 for autoregressive modeling)
input_tokens = tokens[:-1]
target_tokens = tokens[1:]

# Create Datum
datum = Datum(
    model_input=ModelInput.from_ints(input_tokens),
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens))
    }
)
```

#### Training Loop (SFT)

```python
async def train_sft():
    # Setup
    training_client = await service.create_lora_training_client(
        model_name="Qwen/Qwen2.5-7B",
        rank=32
    )
    tokenizer = training_client.get_tokenizer()

    # Training loop
    for epoch in range(3):
        for batch in dataset:
            # Prepare datums
            datums = [create_sft_datum(ex, tokenizer) for ex in batch]

            # Forward-backward
            await training_client.forward_backward(datums, "cross_entropy")

            # Optimizer step
            await training_client.optim_step(AdamParams(learning_rate=2e-4))

    # Save
    await training_client.save_state("final_model")
```

#### What Happens Inside forward_backward (SFT)

```python
# Pseudocode for what Tinker/Worker does

for datum in datums:
    # 1. Forward pass
    logits = model(datum.model_input)  # Shape: [batch, seq_len, vocab_size]

    # 2. Compute cross-entropy loss
    target_tokens = datum.loss_fn_inputs["target_tokens"]
    loss = cross_entropy(logits[:, :-1], target_tokens)

    # 3. Backward pass (accumulate gradients)
    loss.backward()

    # 4. Return logprobs for monitoring
    logprobs = log_softmax(logits)
    return {"logprobs": logprobs.tolist(), "loss": loss.item()}
```

---

### 3.2 Reinforcement Learning (RL)

#### Overview

Train model to maximize rewards through policy gradient methods.

#### RL Concepts

**State (Observation)**: Input to the model (e.g., math problem)
**Action**: Generated tokens (e.g., solution attempt)
**Reward**: Score for the action (e.g., 1.0 if correct, 0.0 if wrong)
**Policy**: The model's probability distribution over actions

#### RL Training Cycle

```
┌─────────────────────────────────────────────────────┐
│  RL Training Iteration                              │
│                                                      │
│  1. Sample Trajectories                             │
│     ├─ For each problem:                            │
│     │  ├─ Sample 16 rollouts from current policy    │
│     │  └─ Compute reward for each rollout           │
│     └─ Collect (state, action, reward) tuples       │
│                                                      │
│  2. Compute Advantages (GRPO)                       │
│     ├─ Group rewards by problem                     │
│     ├─ Center: advantage = reward - mean(group)     │
│     └─ Advantages guide gradient direction          │
│                                                      │
│  3. Create Training Data                            │
│     ├─ Convert trajectories to Datums               │
│     ├─ Include sampled logprobs                     │
│     ├─ Add advantages per token                     │
│     └─ Create mask (0=observation, 1=action)        │
│                                                      │
│  4. Train                                           │
│     ├─ forward_backward(datums, "importance_sampling") │
│     └─ optim_step(adam_params)                      │
│                                                      │
│  5. Repeat                                          │
└─────────────────────────────────────────────────────┘
```

#### Creating Datum for RL

```python
# Trajectory structure
trajectory = {
    "prompt_tokens": [1, 2, 3, ...],       # Problem tokens
    "action_tokens": [100, 101, 102, ...], # Generated solution
    "logprobs": [-0.1, -0.2, -0.3, ...],   # Log probabilities from sampling
    "reward": 1.0                           # 1.0 if correct, 0.0 if wrong
}

# Compute advantage (group-centered)
group_rewards = [traj["reward"] for traj in group]
mean_reward = sum(group_rewards) / len(group_rewards)
advantage = trajectory["reward"] - mean_reward

# Create RL Datum
full_tokens = trajectory["prompt_tokens"] + trajectory["action_tokens"]
input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]

# Logprobs: 0 for prompt, actual for action
prompt_len = len(trajectory["prompt_tokens"])
logprobs = [0.0] * (prompt_len - 1) + trajectory["logprobs"]

# Mask: 0 for prompt, 1 for action
mask = [0.0] * (prompt_len - 1) + [1.0] * len(trajectory["action_tokens"])

# Advantages: broadcast to all tokens
advantages = [advantage] * len(target_tokens)

datum = Datum(
    model_input=ModelInput.from_ints(input_tokens),
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
        "logprobs": TensorData.from_torch(torch.tensor(logprobs)),
        "advantages": TensorData.from_torch(torch.tensor(advantages)),
        "mask": TensorData.from_torch(torch.tensor(mask))
    }
)
```

#### What Happens Inside forward_backward (RL)

```python
# Pseudocode for importance sampling loss

for datum in datums:
    # 1. Forward pass
    logits = model(datum.model_input)

    # 2. Compute current policy logprobs
    target_tokens = datum.loss_fn_inputs["target_tokens"]
    current_logprobs = log_softmax(logits)[:, :-1].gather(-1, target_tokens)

    # 3. Get advantages and mask
    advantages = datum.loss_fn_inputs["advantages"]
    mask = datum.loss_fn_inputs["mask"]

    # 4. Importance sampling loss
    # Only compute loss for action tokens (mask == 1)
    loss = -(advantages * current_logprobs * mask).sum() / mask.sum()

    # 5. Backward pass
    loss.backward()

    return {"logprobs": current_logprobs.tolist(), "loss": loss.item()}
```

#### RL Training Loop (Complete Example)

```python
async def train_rl():
    # Setup
    training_client = await service.create_lora_training_client(
        model_name="Qwen/Qwen2.5-7B",
        rank=32
    )
    tokenizer = training_client.get_tokenizer()

    # Math problems
    problems = load_gsm8k_dataset()

    # Training loop
    for iteration in range(100):
        # 1. Sample trajectories
        sampling_client = await training_client.save_weights_and_get_sampling_client(
            f"policy_iter_{iteration}"
        )

        all_trajectories = []
        for problem in problems:
            prompt = f"Q: {problem['question']}\nA:"
            prompt_tokens = tokenizer.encode(prompt)

            # Sample 16 rollouts per problem
            response = await sampling_client.sample(
                prompt=ModelInput.from_ints(prompt_tokens),
                sampling_params=SamplingParams(max_tokens=256, temperature=1.0),
                num_samples=16
            )

            for seq in response.sequences:
                reward = check_answer(seq.tokens, problem["answer"])
                all_trajectories.append({
                    "prompt_tokens": prompt_tokens,
                    "action_tokens": seq.tokens,
                    "logprobs": seq.logprobs,
                    "reward": reward
                })

        # 2. Compute advantages
        mean_reward = sum(t["reward"] for t in all_trajectories) / len(all_trajectories)
        advantages = [t["reward"] - mean_reward for t in all_trajectories]

        # 3. Create datums
        datums = [create_rl_datum(traj, adv, tokenizer)
                  for traj, adv in zip(all_trajectories, advantages)]

        # 4. Train
        await training_client.forward_backward(datums, "importance_sampling")
        await training_client.optim_step(AdamParams(learning_rate=4e-5))

        print(f"Iter {iteration}: Mean reward = {mean_reward:.3f}")
```

---

### 3.3 Key Differences: SFT vs. RL

| Aspect | SFT | RL |
|--------|-----|-----|
| **Data** | (input, output) pairs | (state, action, reward) tuples |
| **Loss** | Cross-entropy | Importance sampling / PPO |
| **Sampling** | Not needed | Sample trajectories each iteration |
| **Advantages** | Not used | Computed from rewards |
| **Mask** | Not needed | Separates observation from action |
| **Logprobs** | Not stored | Needed for policy gradient |

---

## 4. API Primitives Deep Dive

### 4.1 `forward_backward`

**Purpose**: Compute gradients and accumulate them.

**Signature**:
```python
async def forward_backward(
    datums: List[Datum],
    loss_fn: str
) -> ForwardBackwardResult
```

**Key Points**:
- Gradients are **accumulated**, not applied
- Can call multiple times before `optim_step()`
- Supports gradient accumulation for large batches

**Internal Flow**:
```
For each datum:
  1. Forward pass through model
  2. Compute loss based on loss_fn
  3. Backward pass (.backward())
  4. Store gradients in parameter .grad
  5. Return loss_fn_outputs (logprobs, losses)

Gradients remain in .grad until optim_step()
```

**Example**:
```python
# Gradient accumulation across multiple batches
for mini_batch in split_batch(datums, 4):
    await training_client.forward_backward(mini_batch, "cross_entropy")

# Now apply accumulated gradients
await training_client.optim_step(adam_params)
```

---

### 4.2 `optim_step`

**Purpose**: Apply accumulated gradients to update model weights.

**Signature**:
```python
async def optim_step(
    adam_params: AdamParams
) -> OptimStepResult
```

**Key Points**:
- Uses AdamW optimizer
- Updates **only LoRA parameters** (base model frozen)
- Clears gradients after step

**Internal Flow**:
```
1. Update optimizer hyperparameters (lr, betas, eps)
2. Call optimizer.step()
   - Computes AdamW updates
   - Applies updates to LoRA parameters
3. Call optimizer.zero_grad()
   - Clears accumulated gradients
```

**Example**:
```python
# Learning rate schedule
for iteration in range(100):
    lr = cosine_schedule(iteration)

    await training_client.forward_backward(datums, "cross_entropy")
    await training_client.optim_step(AdamParams(learning_rate=lr))
```

---

### 4.3 `sample`

**Purpose**: Generate text sequences for evaluation or RL.

**Signature**:
```python
async def sample(
    prompt: ModelInput,
    sampling_params: SamplingParams,
    num_samples: int
) -> SampleResponse
```

**Key Points**:
- No gradients computed (inference only)
- Returns tokens + logprobs
- Used for RL trajectory sampling

**Internal Flow**:
```
For each sample:
  1. Run model.generate(...)
     - Temperature, top_p, top_k sampling
     - Stop at max_tokens or stop_sequences
  2. Compute logprobs for generated tokens
  3. Return Sequence(tokens, logprobs)
```

**Example**:
```python
# Sample 16 rollouts for RL
response = await sampling_client.sample(
    prompt=ModelInput.from_ints(prompt_tokens),
    sampling_params=SamplingParams(
        max_tokens=256,
        temperature=1.0,  # Stochastic sampling
        stop=["\n"]
    ),
    num_samples=16
)

for seq in response.sequences:
    reward = compute_reward(seq.tokens)
    print(f"Tokens: {seq.tokens}, Reward: {reward}")
```

---

### 4.4 `save_state` / `load_state`

**Purpose**: Checkpoint training progress.

**What is Saved**:
- LoRA adapter parameters (state_dict)
- Optimizer state (momentum, variance)
- Gradient accumulators (if any)
- Metadata (session_id, model_name, etc.)

**Example**:
```python
# Save checkpoint
await training_client.save_state("checkpoint_100")

# Later, resume training
training_client = await service.create_training_client_from_state(
    "path/to/checkpoint_100.pt"
)
```

---

## 5. Training Cycle Walkthrough

### 5.1 SFT Training Cycle (Step-by-Step)

```
┌──────────────────────────────────────────┐
│ Iteration N                              │
├──────────────────────────────────────────┤
│                                          │
│ 1. Get Batch                             │
│    examples = dataset.get_batch(N)       │
│    [                                     │
│      {"input": "Hello", "output": "Hi"}, │
│      {"input": "Bye", "output": "Goodbye"}│
│    ]                                     │
│                                          │
│ 2. Tokenize & Create Datums              │
│    datums = []                           │
│    for ex in examples:                   │
│      tokens = tokenize(ex.input + ex.output)│
│      input_tokens = tokens[:-1]          │
│      target_tokens = tokens[1:]          │
│      datum = Datum(                      │
│        model_input=input_tokens,         │
│        loss_fn_inputs={"target_tokens": target}│
│      )                                   │
│      datums.append(datum)                │
│                                          │
│ 3. Forward-Backward                      │
│    result = forward_backward(datums, "cross_entropy")│
│                                          │
│    For each datum:                       │
│      logits = model(datum.model_input)   │
│      loss = cross_entropy(logits, target)│
│      loss.backward()  # Accumulate grads │
│                                          │
│ 4. Optimizer Step                        │
│    optim_step(AdamParams(lr=2e-4))       │
│                                          │
│    For each LoRA parameter:              │
│      param = param - lr * grad           │
│    zero_grad()                           │
│                                          │
│ 5. Log Metrics                           │
│    print(f"Loss: {result.loss}")         │
│                                          │
│ 6. Checkpoint (every 100 iters)          │
│    if N % 100 == 0:                      │
│      save_state(f"checkpoint_{N}")       │
│                                          │
└──────────────────────────────────────────┘
```

---

### 5.2 RL Training Cycle (Step-by-Step)

```
┌──────────────────────────────────────────┐
│ Iteration N                              │
├──────────────────────────────────────────┤
│                                          │
│ 1. Get Policy                            │
│    sampling_client = save_weights_and_get_sampling_client()│
│                                          │
│ 2. Sample Trajectories (Parallel)       │
│    for problem in batch_problems:       │
│      for _ in range(16):  # Group size   │
│        seq = sample(prompt, params)      │
│        reward = compute_reward(seq)      │
│        trajectories.append({             │
│          "prompt": prompt,               │
│          "action": seq.tokens,           │
│          "logprobs": seq.logprobs,       │
│          "reward": reward                │
│        })                                │
│                                          │
│ 3. Compute Advantages (GRPO)            │
│    Group trajectories by problem         │
│    For each group:                       │
│      mean = mean(group_rewards)          │
│      for traj in group:                  │
│        traj.advantage = traj.reward - mean│
│                                          │
│ 4. Create RL Datums                     │
│    datums = []                           │
│    for traj in trajectories:             │
│      full_tokens = prompt + action       │
│      input = full_tokens[:-1]            │
│      target = full_tokens[1:]            │
│                                          │
│      # Logprobs: 0 for prompt, actual for action│
│      logprobs = [0]*len(prompt) + traj.logprobs│
│                                          │
│      # Mask: 0 for prompt, 1 for action  │
│      mask = [0]*len(prompt) + [1]*len(action)│
│                                          │
│      # Advantages: broadcast             │
│      advantages = [traj.advantage] * len(target)│
│                                          │
│      datum = Datum(                      │
│        model_input=input,                │
│        loss_fn_inputs={                  │
│          "target_tokens": target,        │
│          "logprobs": logprobs,           │
│          "advantages": advantages,       │
│          "mask": mask                    │
│        }                                 │
│      )                                   │
│      datums.append(datum)                │
│                                          │
│ 5. Forward-Backward (Importance Sampling)│
│    result = forward_backward(datums, "importance_sampling")│
│                                          │
│    For each datum:                       │
│      logits = model(datum.input)         │
│      current_logprobs = log_softmax(logits)│
│      loss = -(advantages * current_logprobs * mask).mean()│
│      loss.backward()                     │
│                                          │
│ 6. Optimizer Step                        │
│    optim_step(AdamParams(lr=4e-5))       │
│                                          │
│ 7. Log Metrics                           │
│    mean_reward = mean(all_rewards)       │
│    print(f"Mean reward: {mean_reward}")  │
│                                          │
│ 8. Checkpoint                            │
│    if N % 20 == 0:                       │
│      save_state(f"checkpoint_{N}")       │
│                                          │
└──────────────────────────────────────────┘
```

---

## 6. LoRA Architecture

### 6.1 LoRA Implementation

**Without LoRA**:
```python
class TransformerLayer:
    def __init__(self, d_model):
        self.W_q = nn.Linear(d_model, d_model)  # Query projection
        self.W_k = nn.Linear(d_model, d_model)  # Key projection
        self.W_v = nn.Linear(d_model, d_model)  # Value projection
        self.W_o = nn.Linear(d_model, d_model)  # Output projection

    def forward(self, x):
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)
        attn = softmax(q @ k.T / sqrt(d_k)) @ v
        out = self.W_o(attn)
        return out

# Training updates ALL weights: W_q, W_k, W_v, W_o
# Memory: O(d_model^2 * num_layers)
```

**With LoRA**:
```python
class TransformerLayerWithLoRA:
    def __init__(self, d_model, lora_rank=32):
        # Frozen base weights
        self.W_q = nn.Linear(d_model, d_model)
        self.W_q.requires_grad = False  # Frozen!

        # LoRA adapters for q_proj
        self.lora_A_q = nn.Linear(d_model, lora_rank)  # Down-project
        self.lora_B_q = nn.Linear(lora_rank, d_model)  # Up-project

        # (Similar for k, v, o projections)

    def forward(self, x):
        # Base computation (frozen)
        q_base = self.W_q(x)

        # LoRA adaptation (trainable)
        q_lora = self.lora_B_q(self.lora_A_q(x))

        # Combined
        q = q_base + q_lora

        # (Continue with attention...)

# Training updates ONLY lora_A, lora_B
# Memory: O(d_model * lora_rank * num_layers)
# If lora_rank=32, d_model=4096: ~1.5% of original parameters
```

### 6.2 LoRA Multiplexing

**Problem**: Multiple clients training different LoRAs on same base model.

**Solution**: Load base model once, swap LoRA adapters.

```
┌─────────────────────────────────────────────┐
│  Base Model (Qwen-7B)                       │
│  • Frozen weights (~15GB)                   │
│  • Shared across all clients                │
│  • Kept in eval mode                        │
└─────────────────────────────────────────────┘
           │
           ├──> LoRA Adapter A (Client 1)
           │    • rank=32, ~100MB
           │    • Training state: gradients, optimizer
           │
           ├──> LoRA Adapter B (Client 2)
           │    • rank=16, ~50MB
           │    • Training state: gradients, optimizer
           │
           └──> LoRA Adapter C (Client 3)
                • rank=64, ~200MB
                • Training state: gradients, optimizer
```

**LRU Eviction**:
```python
# Worker has max 8 LoRAs in memory
# If 9th LoRA needed:
#   1. Find least recently used LoRA
#   2. Save to checkpoint storage
#   3. Remove from memory
#   4. Load new LoRA
```

---

## 7. System Architecture

### 7.1 High-Level Architecture

```
┌────────────────────────────────────────────────────┐
│  External Clients (Python Scripts)                 │
│  • Client A: Training math reasoning               │
│  • Client B: Training chat model                   │
│  • Client C: Training tool use                     │
└────────────────┬───────────────────────────────────┘
                 │ HTTP/gRPC API Requests
                 ▼
┌────────────────────────────────────────────────────┐
│  API Server (Kubernetes Service)                   │
│  • Authentication (client_id → session_id)         │
│  • Request routing                                  │
│  • Response serialization                           │
└────────────────┬───────────────────────────────────┘
                 │ Dispatch to manager
                 ▼
┌────────────────────────────────────────────────────┐
│  Training Session Manager                          │
│  • Manages TrainingSession per client              │
│  • LoRA lifecycle (create, checkpoint, evict)      │
│  • Worker assignment                                │
│  • Request dispatch                                 │
└────────────────┬───────────────────────────────────┘
                 │ Dispatch to workers
                 ▼
┌────────────────────────────────────────────────────┐
│  Training Workers (Kubernetes StatefulSet)         │
│  ┌──────────────┐  ┌──────────────┐               │
│  │  Worker 0    │  │  Worker 1    │  ...           │
│  │  GPU: cuda:0 │  │  GPU: cuda:1 │               │
│  │  LoRAs: 3    │  │  LoRAs: 5    │               │
│  └──────────────┘  └──────────────┘               │
└────────────────┬───────────────────────────────────┘
                 │ Save/load checkpoints
                 ▼
┌────────────────────────────────────────────────────┐
│  Storage (S3 / NFS)                                │
│  • LoRA checkpoints                                │
│  • Optimizer states                                │
│  • Training logs                                   │
└────────────────────────────────────────────────────┘
```

### 7.2 Request Flow

**Example: Client A calls forward_backward**

```
1. Client A → API Server
   POST /api/v1/sessions/{session_id}/forward_backward
   body: {datums: [...], loss_fn: "cross_entropy"}

2. API Server → Training Session Manager
   manager.forward_backward(session_id, datums, loss_fn)

3. Training Session Manager
   • Lookup session: session = sessions[session_id]
   • Check worker: session.worker_id
   • Ensure LoRA loaded on worker

4. Training Session Manager → Worker
   worker.forward_backward(session_id, datums, loss_fn)

5. Worker
   • Get active LoRA: lora = active_loras[session_id]
   • Forward pass: logits = lora.model(datums)
   • Compute loss: loss = cross_entropy(logits, targets)
   • Backward pass: loss.backward()
   • Return result: {loss_fn_outputs: [...]}

6. Worker → Training Session Manager → API Server → Client A
   Response: {loss_fn_outputs: [...]}
```

---

## 8. Implementation Components

### 8.1 Core Types (`shared/types.py`)

**Key Types**:
- `ModelInput`: Input tokens (flat or chunked)
- `Datum`: Training example (model_input + loss_fn_inputs)
- `SamplingParams`: Generation parameters
- `AdamParams`: Optimizer parameters
- `LoRAState`: Complete LoRA checkpoint
- `TrainingSession`: Session metadata

**Example Usage**:
```python
# Create ModelInput
model_input = ModelInput.from_ints([1, 2, 3, 4])

# Create Datum for SFT
datum = Datum(
    model_input=model_input,
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor([2, 3, 4, 5]))
    }
)

# Create LoRAState
lora_state = LoRAState(
    session_id="abc123",
    client_id="client_001",
    model_name="Qwen/Qwen2.5-7B",
    lora_config=LoRAConfig(rank=32),
    lora_parameters={"layer.0.lora_A": tensor(...), ...},
    optimizer_state={...},
    gradient_accumulators={}
)
```

---

### 8.2 Storage Layer (`storage/storage.py`)

**Abstract Interface**:
```python
class Storage(ABC):
    async def save_checkpoint(client_id, name, lora_state) -> str
    async def load_checkpoint(checkpoint_path) -> LoRAState
    async def list_checkpoints(client_id) -> List[str]
    async def delete_checkpoint(checkpoint_path)
```

**Implementations**:
1. `LocalStorage`: Development (local filesystem)
2. `S3Storage`: Production (S3-compatible storage)

**Example**:
```python
# Local storage
storage = LocalStorage(base_path="/tmp/checkpoints")

# Save
checkpoint_path = await storage.save_checkpoint(
    client_id="client_001",
    name="checkpoint_100",
    lora_state=lora_state
)
# Returns: "local:///tmp/checkpoints/client_001/checkpoint_100.pt"

# Load
lora_state = await storage.load_checkpoint(checkpoint_path)
```

---

### 8.3 Training Worker (`training_worker/worker.py`)

**Core Responsibilities**:
- Load base models (Qwen, Llama)
- Manage LoRA adapters (initialize, load, evict)
- Execute training operations (forward_backward, optim_step, sample)
- Checkpoint management

**Key Methods**:
```python
class TrainingWorker:
    async def initialize_lora(session_id, model_name, lora_rank)
    async def load_lora(session_id, lora_state)
    async def forward_backward(session_id, datums, loss_fn) -> ForwardBackwardResult
    async def optim_step(session_id, adam_params) -> OptimStepResult
    async def sample(session_id, prompt, params, num_samples) -> SampleResponse
    async def get_lora_state(session_id) -> LoRAState
```

**Example**:
```python
# Initialize worker
worker = TrainingWorker(
    worker_id=0,
    device="cuda:0",
    storage=storage
)

# Initialize LoRA
await worker.initialize_lora(
    session_id="abc123",
    client_id="client_001",
    model_name="Qwen/Qwen2.5-7B",
    lora_rank=32
)

# Train
result = await worker.forward_backward(
    session_id="abc123",
    datums=[datum1, datum2],
    loss_fn="cross_entropy"
)

await worker.optim_step(
    session_id="abc123",
    adam_params=AdamParams(learning_rate=2e-4)
)
```

---

## 9. Kubernetes Deployment

### 9.1 Architecture

```
┌─────────────────────────────────────────────┐
│  Kubernetes Cluster                         │
│                                             │
│  ┌───────────────────────────────────────┐ │
│  │  API Server Pods (CPU)                │ │
│  │  • Replicas: 3                        │ │
│  │  • Service: LoadBalancer              │ │
│  └───────────────────────────────────────┘ │
│                                             │
│  ┌───────────────────────────────────────┐ │
│  │  Worker Pods (GPU)                    │ │
│  │  • StatefulSet: 4 replicas            │ │
│  │  • 1 GPU per pod                      │ │
│  │  • Node selector: gpu=true            │ │
│  └───────────────────────────────────────┘ │
│                                             │
│  ┌───────────────────────────────────────┐ │
│  │  Storage                              │ │
│  │  • Base models: NFS PVC (ReadOnlyMany)│ │
│  │  • Checkpoints: S3 (MinIO)            │ │
│  └───────────────────────────────────────┘ │
└─────────────────────────────────────────────┘
```

### 9.2 Key Kubernetes Resources

**API Server Deployment**:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tinker-api-server
spec:
  replicas: 3
  selector:
    matchLabels:
      app: api-server
  template:
    spec:
      containers:
      - name: api-server
        image: tinker-digital-duplicate/api-server:latest
        resources:
          requests:
            cpu: "2"
            memory: "4Gi"
```

**Worker StatefulSet**:
```yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: tinker-worker
spec:
  replicas: 4
  selector:
    matchLabels:
      app: worker
  template:
    spec:
      nodeSelector:
        accelerator: nvidia-gpu
      containers:
      - name: worker
        image: tinker-digital-duplicate/worker:latest
        resources:
          requests:
            nvidia.com/gpu: 1
            cpu: "8"
            memory: "32Gi"
        volumeMounts:
        - name: base-models
          mountPath: /models
          readOnly: true
```

---

## 10. Learning Path

### 10.1 Study Order

**Phase 1: Understand Tinker API**
1. Read `TINKER_API_COMPLETE_REFERENCE.md`
2. Study the 4 core primitives:
   - forward_backward
   - optim_step
   - sample
   - save_state
3. Understand data types: Datum, ModelInput, SamplingParams

**Phase 2: Understand Training Paradigms**
1. SFT: Cross-entropy loss, input-output pairs
2. RL: Policy gradients, trajectories, rewards, advantages
3. GRPO: Group-relative policy optimization
4. Compare loss functions: cross_entropy vs importance_sampling

**Phase 3: Understand LoRA**
1. Read LoRA paper: https://arxiv.org/abs/2106.09685
2. Understand LoRA math: W + B*A
3. Study PEFT library: https://github.com/huggingface/peft
4. Experiment with LoRA locally (see examples)

**Phase 4: Study System Architecture**
1. Read `IMPLEMENTATION_SPEC.md`
2. Understand component responsibilities:
   - API Server: Request routing
   - Training Session Manager: LoRA lifecycle
   - Training Worker: Execution
   - Storage: Checkpoints
3. Study multi-client isolation
4. Understand LRU eviction

**Phase 5: Study Implementation**
1. Read `shared/types.py`: All data structures
2. Read `storage/storage.py`: Checkpoint management
3. Read `training_worker/worker.py`: Training execution
4. Understand async patterns

**Phase 6: Hands-On**
1. Run SFT example locally
2. Run RL example locally
3. Deploy to Kubernetes
4. Test multi-client scenarios

---

### 10.2 Hands-On Exercises

#### Exercise 1: Local LoRA Training (SFT)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType

# 1. Load base model
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B",  # Small model for testing
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# 2. Add LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=32,
    lora_alpha=64,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 3. Prepare data
examples = [
    {"input": "Translate to French: Hello", "output": "Bonjour"},
    {"input": "Translate to French: Goodbye", "output": "Au revoir"},
]

# 4. Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

for epoch in range(3):
    for ex in examples:
        # Tokenize
        text = f"{ex['input']}\n{ex['output']}"
        tokens = tokenizer.encode(text, return_tensors="pt").to(model.device)

        # Forward
        outputs = model(tokens)
        logits = outputs.logits

        # Loss
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            tokens[:, 1:].reshape(-1)
        )

        # Backward
        loss.backward()

        # Step
        optimizer.step()
        optimizer.zero_grad()

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# 5. Test
test_input = "Translate to French: Good morning"
tokens = tokenizer.encode(test_input, return_tensors="pt").to(model.device)
output = model.generate(tokens, max_new_tokens=20)
print(tokenizer.decode(output[0]))
```

#### Exercise 2: Understanding Importance Sampling Loss

```python
import torch
import torch.nn.functional as F

# Mock data
seq_len = 10
vocab_size = 100
batch_size = 1

# Trajectory from RL sampling
trajectory = {
    "prompt_len": 5,
    "action_len": 5,
    "tokens": torch.randint(0, vocab_size, (seq_len,)),
    "sampled_logprobs": torch.randn(5),  # Only for action tokens
    "reward": 1.0
}

# Advantage (reward - baseline)
advantage = trajectory["reward"] - 0.5  # baseline = 0.5

# Create mask: 0 for prompt, 1 for action
mask = torch.cat([
    torch.zeros(trajectory["prompt_len"] - 1),
    torch.ones(trajectory["action_len"])
])

# Current policy logits
logits = torch.randn(1, seq_len - 1, vocab_size)
current_logprobs = F.log_softmax(logits, dim=-1)

# Get logprobs for actual tokens
target_tokens = trajectory["tokens"][1:]  # Shifted
token_logprobs = current_logprobs[0].gather(1, target_tokens.unsqueeze(-1)).squeeze(-1)

# Importance sampling loss
advantages = torch.full_like(token_logprobs, advantage)
loss = -(advantages * token_logprobs * mask).sum() / mask.sum()

print(f"Advantage: {advantage}")
print(f"Mask: {mask}")
print(f"Token logprobs: {token_logprobs}")
print(f"Loss: {loss.item()}")
```

---

### 10.3 Additional Resources

**Papers**:
- LoRA: https://arxiv.org/abs/2106.09685
- RLHF: https://arxiv.org/abs/2203.02155
- PPO: https://arxiv.org/abs/1707.06347

**Code**:
- Tinker Cookbook: https://github.com/thinking-machines-lab/tinker-cookbook
- PEFT Library: https://github.com/huggingface/peft
- Transformers: https://github.com/huggingface/transformers

**Blogs**:
- Tinker Announcement: https://thinkingmachines.ai/blog/announcing-tinker/
- PEFT Guide: https://huggingface.co/blog/peft

---

## Summary

### What You've Learned

1. **Tinker API**: 4 core primitives (forward_backward, optim_step, sample, save_state)
2. **Training Paradigms**: SFT vs RL, loss functions, data formats
3. **LoRA**: Efficient fine-tuning, adapter architecture, multiplexing
4. **System Architecture**: API Server, Training Session Manager, Workers, Storage
5. **Implementation**: Core types, storage layer, training worker
6. **Kubernetes**: Multi-pod deployment, GPU scheduling, persistent storage
7. **Training Cycles**: Step-by-step walkthrough of SFT and RL iterations

### Key Takeaways

- **Tinker abstracts infrastructure but exposes control**: You control the training loop, data, and loss
- **LoRA enables multi-client training**: Freeze base model, train small adapters
- **Digital duplicate replicates Tinker locally**: Same API, self-hosted, Kubernetes-based
- **Training cycles differ by paradigm**: SFT uses cross-entropy, RL uses policy gradients
- **System is modular**: Storage, worker, manager, API server are independent

### Next Steps

1. **Run local experiments**: Exercise 1 and 2 above
2. **Deploy to K8s**: Follow implementation spec
3. **Test multi-client**: Create multiple training sessions
4. **Extend**: Add DPO loss, reward model training, etc.
5. **Contribute**: Improve implementation, add features

Happy learning! 🚀
```
