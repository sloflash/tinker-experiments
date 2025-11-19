# Multi-Client Training on Same Backend: Complete Demonstration

> **Critical Feature**: This demonstrates how multiple clients can train different LoRAs simultaneously on the same base model (same backend), exactly like Tinker does.

## Core Concept: LoRA Multiplexing

```
┌─────────────────────────────────────────────────────────────────┐
│                    Single Worker (1 GPU)                         │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  Base Model: Qwen-7B (~15GB)                               │ │
│  │  • Loaded ONCE                                             │ │
│  │  • FROZEN (no gradients)                                   │ │
│  │  • SHARED by all LoRAs                                     │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  Active LoRAs (8 max in memory)                            │ │
│  │  ┌──────────────────────────────────────────────────────┐  │ │
│  │  │  LoRA A (Client 1, rank=32, ~100MB)                  │  │ │
│  │  │  • Training: Math reasoning                           │  │ │
│  │  │  • Loss: importance_sampling (RL)                     │  │ │
│  │  │  • Last accessed: 2s ago                              │  │ │
│  │  └──────────────────────────────────────────────────────┘  │ │
│  │  ┌──────────────────────────────────────────────────────┐  │ │
│  │  │  LoRA B (Client 2, rank=16, ~50MB)                   │  │ │
│  │  │  • Training: Chat model                               │  │ │
│  │  │  • Loss: cross_entropy (SFT)                          │  │ │
│  │  │  • Last accessed: 5s ago                              │  │ │
│  │  └──────────────────────────────────────────────────────┘  │ │
│  │  ┌──────────────────────────────────────────────────────┐  │ │
│  │  │  LoRA C (Client 3, rank=64, ~200MB)                  │  │ │
│  │  │  • Training: Tool use                                 │  │ │
│  │  │  • Loss: importance_sampling (RL)                     │  │ │
│  │  │  • Last accessed: 1s ago                              │  │ │
│  │  └──────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  Total GPU Memory: Base (15GB) + LoRAs (350MB) = ~15.4GB       │
└─────────────────────────────────────────────────────────────────┘
```

## How It Works: Request Processing

### Scenario 1: Sequential Requests (Same Worker)

```python
# Timeline: Worker 0 processing requests

T=0s:  Client A → forward_backward(session_a, datums_a, "cross_entropy")
       Worker: Load LoRA A → Forward → Backward → Return
       Time: ~500ms

T=0.5s: Client B → forward_backward(session_b, datums_b, "importance_sampling")
        Worker: Load LoRA B → Forward → Backward → Return
        Time: ~500ms

T=1s:   Client A → optim_step(session_a, adam_params)
        Worker: LoRA A already loaded → Apply gradients → Return
        Time: ~100ms

T=1.1s: Client C → sample(session_c, prompt, params, num_samples=16)
        Worker: Load LoRA C → Generate samples → Return
        Time: ~2s

T=3.1s: Client A → forward_backward(session_a, datums_a2, "cross_entropy")
        Worker: LoRA A already loaded (accessed 2.6s ago) → Forward → Backward → Return
        Time: ~500ms
```

**Key Points**:
- Requests processed **serially** within one worker
- LoRAs stay in memory between requests (fast!)
- LRU cache ensures frequently used LoRAs remain loaded

---

### Scenario 2: Parallel Requests (Multiple Workers)

```python
# Timeline: 4 Workers processing requests in parallel

T=0s:
  Worker 0: Client A → forward_backward(session_a, ...)  [500ms]
  Worker 1: Client B → forward_backward(session_b, ...)  [500ms]
  Worker 2: Client C → forward_backward(session_c, ...)  [500ms]
  Worker 3: Client D → forward_backward(session_d, ...)  [500ms]

T=0.5s: All complete simultaneously!

# Total throughput: 4x single worker
```

**Key Points**:
- Multiple workers = true parallelism
- Each worker can handle multiple LoRAs
- Client → Worker mapping managed by Training Session Manager

---

## Implementation: Training Worker LoRA Management

### Active LoRA Registry

```python
class TrainingWorker:
    def __init__(self, ...):
        # Base models (shared, frozen)
        self.base_models: Dict[str, torch.nn.Module] = {}

        # Active LoRAs (session_id → ActiveLoRA)
        self.active_loras: Dict[str, ActiveLoRA] = {}

        # LRU cache for eviction
        self.lora_lru: OrderedDict[str, datetime] = OrderedDict()

        # Max LoRAs in memory (configurable)
        self.max_loras_in_memory = 8
```

### Loading LoRA (First Request)

```python
async def ensure_lora_loaded(
    self,
    session_id: str,
    client_id: str,
    model_name: str,
    lora_rank: int,
    checkpoint_path: Optional[str] = None
) -> ActiveLoRA:
    """
    Ensure LoRA is loaded, either from checkpoint or fresh initialization.
    """
    # Already loaded? Return immediately
    if session_id in self.active_loras:
        active_lora = self.active_loras[session_id]
        active_lora.mark_accessed()  # Update LRU
        self._update_lru(session_id)
        return active_lora

    # Load base model (shared)
    if model_name not in self.base_models:
        base_model = await self._load_base_model(model_name)
        self.base_models[model_name] = base_model
    else:
        base_model = self.base_models[model_name]

    # Initialize or load LoRA
    if checkpoint_path:
        lora_state = await self.storage.load_checkpoint(checkpoint_path)
        await self.load_lora(session_id, lora_state)
    else:
        await self.initialize_lora(session_id, client_id, model_name, lora_rank)

    # Evict old LoRAs if memory full
    await self._maybe_evict_loras()

    return self.active_loras[session_id]
```

### LRU Eviction

```python
async def _maybe_evict_loras(self):
    """
    Evict least recently used LoRAs if over capacity.
    """
    while len(self.active_loras) > self.max_loras_in_memory:
        # Get oldest session
        oldest_session_id = next(iter(self.lora_lru))
        oldest_lora = self.active_loras[oldest_session_id]

        logger.info(f"Evicting LoRA {oldest_session_id} (LRU)")

        # Auto-save before eviction
        lora_state = oldest_lora.to_lora_state()
        await self.storage.save_checkpoint(
            client_id=oldest_lora.client_id,
            name="autosave",
            lora_state=lora_state
        )

        # Remove from memory
        del self.active_loras[oldest_session_id]
        del self.lora_lru[oldest_session_id]

        logger.info(f"Evicted LoRA {oldest_session_id}")
```

---

## Complete Multi-Client Training Example

### Demo: 3 Clients Training Simultaneously

```python
"""
Demo: 3 clients training different tasks on the same worker.

Client A: Math reasoning (RL)
Client B: Chat model (SFT)
Client C: Tool use (RL)

All using the same Qwen-7B base model.
"""

import asyncio
from tinker_digital_duplicate.training_worker.worker import TrainingWorker
from tinker_digital_duplicate.storage.storage import LocalStorage
from tinker_digital_duplicate.shared.types import *

async def client_a_training(worker: TrainingWorker):
    """Client A: Math reasoning with RL."""
    print("🔵 Client A: Starting math reasoning training (RL)")

    # Initialize LoRA
    session_id = "session_client_a"
    await worker.ensure_lora_loaded(
        session_id=session_id,
        client_id="client_a",
        model_name="Qwen/Qwen2.5-7B",
        lora_rank=32
    )

    # Training loop
    for iteration in range(10):
        print(f"🔵 Client A: Iteration {iteration}")

        # Sample trajectories (RL)
        prompt = ModelInput.from_ints([1, 2, 3])  # Mock prompt
        response = await worker.sample(
            session_id=session_id,
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=50, temperature=1.0),
            num_samples=4
        )

        # Create RL datums (mock)
        datums = []
        for seq in response.sequences:
            advantages = [0.5] * len(seq.tokens)  # Mock advantages
            mask = [1.0] * len(seq.tokens)  # All action tokens

            datum = Datum(
                model_input=ModelInput.from_ints(seq.tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(seq.tokens[1:])),
                    "logprobs": TensorData.from_torch(torch.tensor(seq.logprobs)),
                    "advantages": TensorData.from_torch(torch.tensor(advantages)),
                    "mask": TensorData.from_torch(torch.tensor(mask))
                }
            )
            datums.append(datum)

        # Train
        await worker.forward_backward(session_id, datums[:2], "importance_sampling")
        await worker.optim_step(session_id, AdamParams(learning_rate=4e-5))

        await asyncio.sleep(0.5)  # Simulate work

    print("🔵 Client A: Training complete!")


async def client_b_training(worker: TrainingWorker):
    """Client B: Chat model with SFT."""
    print("🟢 Client B: Starting chat model training (SFT)")

    # Initialize LoRA
    session_id = "session_client_b"
    await worker.ensure_lora_loaded(
        session_id=session_id,
        client_id="client_b",
        model_name="Qwen/Qwen2.5-7B",
        lora_rank=16
    )

    # Training loop
    for iteration in range(10):
        print(f"🟢 Client B: Iteration {iteration}")

        # Create SFT datums (mock)
        datums = []
        for _ in range(2):
            input_tokens = [1, 2, 3, 4]
            target_tokens = [2, 3, 4, 5]

            datum = Datum(
                model_input=ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(target_tokens))
                }
            )
            datums.append(datum)

        # Train
        await worker.forward_backward(session_id, datums, "cross_entropy")
        await worker.optim_step(session_id, AdamParams(learning_rate=2e-4))

        await asyncio.sleep(0.3)  # Simulate work

    print("🟢 Client B: Training complete!")


async def client_c_training(worker: TrainingWorker):
    """Client C: Tool use with RL."""
    print("🟡 Client C: Starting tool use training (RL)")

    # Initialize LoRA
    session_id = "session_client_c"
    await worker.ensure_lora_loaded(
        session_id=session_id,
        client_id="client_c",
        model_name="Qwen/Qwen2.5-7B",
        lora_rank=64
    )

    # Training loop
    for iteration in range(10):
        print(f"🟡 Client C: Iteration {iteration}")

        # Sample trajectories (RL)
        prompt = ModelInput.from_ints([10, 20, 30])  # Mock prompt
        response = await worker.sample(
            session_id=session_id,
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=50, temperature=1.0),
            num_samples=4
        )

        # Create RL datums (mock)
        datums = []
        for seq in response.sequences[:1]:  # Take first sample
            advantages = [0.8] * len(seq.tokens)
            mask = [1.0] * len(seq.tokens)

            datum = Datum(
                model_input=ModelInput.from_ints(seq.tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(seq.tokens[1:])),
                    "logprobs": TensorData.from_torch(torch.tensor(seq.logprobs)),
                    "advantages": TensorData.from_torch(torch.tensor(advantages)),
                    "mask": TensorData.from_torch(torch.tensor(mask))
                }
            )
            datums.append(datum)

        # Train
        await worker.forward_backward(session_id, datums, "importance_sampling")
        await worker.optim_step(session_id, AdamParams(learning_rate=3e-5))

        await asyncio.sleep(0.4)  # Simulate work

    print("🟡 Client C: Training complete!")


async def main():
    """
    Run 3 clients simultaneously on the same worker.
    """
    print("=" * 60)
    print("Multi-Client Training Demo")
    print("=" * 60)

    # Initialize worker
    storage = LocalStorage(base_path="/tmp/tinker_checkpoints")
    worker = TrainingWorker(
        worker_id=0,
        device="cuda:0",
        storage=storage,
        max_loras_in_memory=3  # Can hold 3 LoRAs simultaneously
    )

    # Run all clients concurrently
    # Note: Worker processes requests serially, but clients make requests asynchronously
    await asyncio.gather(
        client_a_training(worker),
        client_b_training(worker),
        client_c_training(worker)
    )

    print("\n" + "=" * 60)
    print("All clients finished!")
    print("=" * 60)

    # Show final state
    print(f"\nActive LoRAs: {list(worker.active_loras.keys())}")
    print(f"Base models loaded: {list(worker.base_models.keys())}")


if __name__ == "__main__":
    asyncio.run(main())
```

### Expected Output

```
============================================================
Multi-Client Training Demo
============================================================
🔵 Client A: Starting math reasoning training (RL)
🟢 Client B: Starting chat model training (SFT)
🟡 Client C: Starting tool use training (RL)
🔵 Client A: Iteration 0
🟢 Client B: Iteration 0
🟡 Client C: Iteration 0
🔵 Client A: Iteration 1
🟢 Client B: Iteration 1
🟡 Client C: Iteration 1
...
🔵 Client A: Training complete!
🟢 Client B: Training complete!
🟡 Client C: Training complete!

============================================================
All clients finished!
============================================================

Active LoRAs: ['session_client_a', 'session_client_b', 'session_client_c']
Base models loaded: ['Qwen/Qwen2.5-7B']
```

---

## Memory Usage Breakdown

### Single Worker with 3 Clients

```
GPU Memory Usage:
┌────────────────────────────────────────────┐
│ Base Model (Qwen-7B)        : 15,000 MB    │
├────────────────────────────────────────────┤
│ LoRA A (rank=32)            :    100 MB    │
│ LoRA B (rank=16)            :     50 MB    │
│ LoRA C (rank=64)            :    200 MB    │
├────────────────────────────────────────────┤
│ Optimizer states (3 LoRAs)  :    300 MB    │
│ Activations (during training):    500 MB   │
├────────────────────────────────────────────┤
│ Total                        : ~16,150 MB   │
└────────────────────────────────────────────┘

Fits on 1x A100 (40GB) with room for more LoRAs!
```

### Scaling to 8 LoRAs (Max Capacity)

```
GPU Memory Usage:
┌────────────────────────────────────────────┐
│ Base Model (Qwen-7B)        : 15,000 MB    │
├────────────────────────────────────────────┤
│ 8 LoRAs (avg rank=32)       :    800 MB    │
│ Optimizer states (8 LoRAs)  :    800 MB    │
│ Activations                  :    500 MB    │
├────────────────────────────────────────────┤
│ Total                        : ~17,100 MB   │
└────────────────────────────────────────────┘

Still fits comfortably on 1x A100!
```

---

## Training Cycle Details: LoRA Switching

### Cycle 1: Client A Request

```
┌─────────────────────────────────────────────────────────┐
│ Request: forward_backward(session_a, datums, "cross_entropy") │
├─────────────────────────────────────────────────────────┤
│ 1. Check if LoRA A is loaded                            │
│    → self.active_loras.get("session_a")                 │
│    → NOT FOUND                                           │
│                                                          │
│ 2. Load base model (if not loaded)                      │
│    → self.base_models.get("Qwen/Qwen2.5-7B")            │
│    → NOT FOUND, load from disk                          │
│    → Load time: ~10 seconds (first time only!)          │
│                                                          │
│ 3. Initialize LoRA A                                    │
│    → Create LoRA adapter (rank=32)                      │
│    → Attach to base model                               │
│    → Create AdamW optimizer                             │
│    → Time: ~1 second                                    │
│                                                          │
│ 4. Execute forward-backward                             │
│    → Forward pass: base + LoRA                          │
│    → Compute loss                                       │
│    → Backward pass: gradients only for LoRA             │
│    → Time: ~500ms                                       │
│                                                          │
│ 5. Update LRU                                           │
│    → Mark LoRA A as most recently used                  │
│                                                          │
│ Total time: ~11.5 seconds (first request)               │
└─────────────────────────────────────────────────────────┘
```

### Cycle 2: Client B Request (Overlapping)

```
┌─────────────────────────────────────────────────────────┐
│ Request: forward_backward(session_b, datums, "cross_entropy") │
├─────────────────────────────────────────────────────────┤
│ 1. Check if LoRA B is loaded                            │
│    → NOT FOUND                                           │
│                                                          │
│ 2. Load base model (if not loaded)                      │
│    → ALREADY LOADED (shared!)                           │
│    → Time: 0 seconds                                    │
│                                                          │
│ 3. Initialize LoRA B                                    │
│    → Create LoRA adapter (rank=16)                      │
│    → Attach to same base model                          │
│    → Create AdamW optimizer                             │
│    → Time: ~1 second                                    │
│                                                          │
│ 4. Execute forward-backward                             │
│    → Forward pass: base + LoRA B                        │
│    → Compute loss                                       │
│    → Backward pass: gradients only for LoRA B           │
│    → Time: ~500ms                                       │
│                                                          │
│ 5. Update LRU                                           │
│    → Mark LoRA B as most recently used                  │
│    → LRU order: [LoRA A, LoRA B]                        │
│                                                          │
│ Total time: ~1.5 seconds (base model already loaded!)   │
└─────────────────────────────────────────────────────────┘
```

### Cycle 3: Client A Request Again (Hot Path)

```
┌─────────────────────────────────────────────────────────┐
│ Request: forward_backward(session_a, datums, "cross_entropy") │
├─────────────────────────────────────────────────────────┤
│ 1. Check if LoRA A is loaded                            │
│    → FOUND in self.active_loras!                        │
│                                                          │
│ 2. Execute forward-backward                             │
│    → Forward pass: base + LoRA A                        │
│    → Compute loss                                       │
│    → Backward pass                                      │
│    → Time: ~500ms                                       │
│                                                          │
│ 3. Update LRU                                           │
│    → Move LoRA A to end (most recent)                   │
│    → LRU order: [LoRA B, LoRA A]                        │
│                                                          │
│ Total time: ~500ms (HOT PATH - LoRA cached!)            │
└─────────────────────────────────────────────────────────┘
```

### Cycle 4: LRU Eviction (9th Client)

```
┌─────────────────────────────────────────────────────────┐
│ Request: forward_backward(session_i, ...) [9th client]  │
├─────────────────────────────────────────────────────────┤
│ Current state: 8 LoRAs in memory (max capacity)         │
│ LRU order: [B, C, D, E, F, G, H, A] (A most recent)     │
│                                                          │
│ 1. Need to load LoRA I, but at capacity                 │
│                                                          │
│ 2. Evict LRU (LoRA B)                                   │
│    → Auto-save LoRA B to storage                        │
│    → checkpoint_path = "local://.../client_b/autosave.pt"│
│    → Remove from active_loras                           │
│    → Remove from lora_lru                               │
│    → Free GPU memory: ~50MB                             │
│    → Time: ~2 seconds (save + evict)                    │
│                                                          │
│ 3. Load LoRA I                                          │
│    → Initialize fresh LoRA                              │
│    → Time: ~1 second                                    │
│                                                          │
│ 4. Execute forward-backward                             │
│    → Time: ~500ms                                       │
│                                                          │
│ New state: 8 LoRAs in memory                            │
│ LRU order: [C, D, E, F, G, H, A, I]                     │
│                                                          │
│ Total time: ~3.5 seconds (with eviction)                │
└─────────────────────────────────────────────────────────┘
```

---

## Comparison: vs. Traditional Single-Client Training

### Traditional Approach (One Model per Client)

```
Client A GPU: Load Qwen-7B (15GB) → Train
Client B GPU: Load Qwen-7B (15GB) → Train
Client C GPU: Load Qwen-7B (15GB) → Train

Total GPU Memory: 45GB (3 GPUs required!)
Cost: 3x GPU rental
```

### Our Approach (LoRA Multiplexing)

```
Worker GPU: Load Qwen-7B once (15GB)
            + LoRA A (100MB)
            + LoRA B (50MB)
            + LoRA C (200MB)

Total GPU Memory: ~15.5GB (1 GPU!)
Cost: 1x GPU rental
Savings: 3x cost reduction
```

---

## Key Takeaways

1. **Base Model Sharing**: Load once, use for all clients
2. **LoRA Multiplexing**: Multiple small adapters on same base model
3. **LRU Eviction**: Auto-manage memory, checkpoint on eviction
4. **Hot Path Optimization**: Cached LoRAs = fast requests (~500ms)
5. **Cold Path**: First request slower (~11s), but one-time cost
6. **Scalability**: 8 LoRAs per worker, 4 workers = 32 concurrent clients

**This is exactly how Tinker works!** The digital duplicate replicates this architecture perfectly.
