# Digital Duplicate of Tinker: Implementation Specification

> **Summary**: This specification defines a self-hosted, Kubernetes-based training system that replicates Tinker's API and training capabilities for LoRA fine-tuning. The system will support multiple concurrent clients, each with their own LoRA adapters, training on shared base models (Qwen, Llama, etc.) using PyTorch.

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Core Components](#core-components)
4. [API Specification](#api-specification)
5. [LoRA Management](#lora-management)
6. [Training Cycle Implementation](#training-cycle-implementation)
7. [Kubernetes Deployment](#kubernetes-deployment)
8. [Storage and State Management](#storage-and-state-management)
9. [Multi-Client Isolation](#multi-client-isolation)
10. [Implementation Roadmap](#implementation-roadmap)

---

## System Overview

### Goals

Build a **self-hosted alternative to Tinker** that:

1. **Exposes Tinker-compatible API**: Same primitives (`forward_backward`, `optim_step`, `sample`, `save_state`)
2. **Supports multiple clients**: Each client gets their own LoRA adapter
3. **Runs on Kubernetes**: Scalable, fault-tolerant deployment
4. **Manages LoRA lifecycle**: Create → Train → Checkpoint → Resume
5. **Supports SFT, RL, RFT**: All training paradigms
6. **Handles Qwen + LoRA**: Focus on Qwen models with LoRA adapters

### Non-Goals (V1)

- Full fine-tuning (LoRA only)
- Multi-node distributed training (single GPU per worker)
- Automatic scaling based on load
- Multi-GPU tensor parallelism (future work)

---

## Architecture

### High-Level Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                         Client Layer                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │  Client A    │  │  Client B    │  │  Client C    │  ...     │
│  │  (Python SDK)│  │  (Python SDK)│  │  (Python SDK)│         │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘         │
└─────────┼──────────────────┼──────────────────┼────────────────┘
          │                  │                  │
          │    HTTP/gRPC API Requests           │
          ▼                  ▼                  ▼
┌────────────────────────────────────────────────────────────────┐
│                      API Gateway (K8s Service)                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  • Request routing                                        │  │
│  │  • Authentication (client_id → LoRA mapping)             │  │
│  │  • Rate limiting                                          │  │
│  └──────────────────────────────────────────────────────────┘  │
└───────────────────────────┬────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│              Training Cycle Manager (K8s Deployment)            │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  TrainingSessionManager                                   │  │
│  │  • Manages TrainingSession per client                     │  │
│  │  • LoRA lifecycle (create, load, checkpoint)              │  │
│  │  • Request dispatch to workers                            │  │
│  │  • Gradient accumulation state                            │  │
│  │  • Checkpoint scheduling                                  │  │
│  └────────────┬─────────────────────────────────────────────┘  │
└───────────────┼────────────────────────────────────────────────┘
                │ Dispatches to workers
                ▼
┌────────────────────────────────────────────────────────────────┐
│           Training Workers (K8s StatefulSet + GPUs)             │
│  ┌──────────────────────┐  ┌──────────────────────┐           │
│  │  Worker Pod 0        │  │  Worker Pod 1        │  ...       │
│  │  ┌────────────────┐  │  │  ┌────────────────┐  │           │
│  │  │ Base Model     │  │  │  │ Base Model     │  │           │
│  │  │ (Qwen)         │  │  │  │ (Qwen)         │  │           │
│  │  │ Frozen weights │  │  │  │ Frozen weights │  │           │
│  │  └────────────────┘  │  │  └────────────────┘  │           │
│  │  ┌────────────────┐  │  │  ┌────────────────┐  │           │
│  │  │ LoRA Registry  │  │  │  │ LoRA Registry  │  │           │
│  │  │ - LoRA A (r=32)│  │  │  │ - LoRA B (r=16)│  │           │
│  │  │ - LoRA C (r=64)│  │  │  │ - LoRA D (r=32)│  │           │
│  │  └────────────────┘  │  │  └────────────────┘  │           │
│  │  • Forward/Backward  │  │  • Forward/Backward  │           │
│  │  • Sampling          │  │  • Sampling          │           │
│  │  • GPU: cuda:0       │  │  • GPU: cuda:1       │           │
│  └──────────────────────┘  └──────────────────────┘           │
└────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│            Persistent Storage (K8s PVC / S3)                    │
│  • Base model weights (read-only)                               │
│  • LoRA checkpoints (per client)                                │
│  • Optimizer state (per client)                                 │
│  • Training logs                                                │
└────────────────────────────────────────────────────────────────┘
```

### Data Flow

#### 1. Client Creates Training Session
```
Client → API Gateway → TrainingSessionManager
    → Create TrainingSession
    → Initialize LoRA adapter (rank=32)
    → Assign to Worker Pool
    → Return session_id
```

#### 2. Training Request (forward_backward + optim_step)
```
Client → forward_backward(datums, "cross_entropy")
    → API Gateway (auth: session_id → client_id)
    → TrainingSessionManager
        → Load LoRA state (if not in memory)
        → Dispatch to Worker with GPU
        → Worker.forward_backward()
            → Apply LoRA to base model
            → Forward pass
            → Compute loss
            → Backward pass (accumulate gradients)
            → Return loss_fn_outputs
        ← Return ForwardBackwardResult
    ← Return to client

Client → optim_step(adam_params)
    → API Gateway
    → TrainingSessionManager
        → Worker.optim_step()
            → Apply AdamW to LoRA parameters
            → Clear accumulated gradients
            → Return OptimStepResult
        ← Return to manager
    ← Return to client
```

#### 3. Sampling Request
```
Client → sample(prompt, sampling_params, num_samples)
    → API Gateway
    → TrainingSessionManager
        → Load LoRA state
        → Dispatch to Worker
        → Worker.sample()
            → Apply LoRA to base model
            → Generate tokens (no gradients)
            → Return sequences with logprobs
        ← Return SampleResponse
    ← Return to client
```

#### 4. Checkpoint
```
Client → save_state("checkpoint_100")
    → API Gateway
    → TrainingSessionManager
        → Worker.save_state()
            → Serialize LoRA parameters
            → Serialize optimizer state
            → Serialize gradient accumulators
            → Write to persistent storage
        ← Return checkpoint_path
    ← Return SaveStateResult
```

---

## Core Components

### 1. API Server (FastAPI/gRPC)

**Responsibilities**:
- Expose Tinker-compatible API endpoints
- Client authentication and authorization
- Request validation and serialization
- Route requests to TrainingSessionManager

**Endpoints**:
```python
POST /api/v1/sessions/create_lora_training
    → body: {model_name: str, rank: int}
    ← {session_id: str, client_id: str}

POST /api/v1/sessions/{session_id}/forward_backward
    → body: {datums: List[Datum], loss_fn: str}
    ← {loss_fn_outputs: List[Dict]}

POST /api/v1/sessions/{session_id}/optim_step
    → body: {adam_params: AdamParams}
    ← {status: str}

POST /api/v1/sessions/{session_id}/sample
    → body: {prompt: ModelInput, sampling_params: SamplingParams, num_samples: int}
    ← {sequences: List[Sequence]}

POST /api/v1/sessions/{session_id}/save_state
    → body: {name: str}
    ← {checkpoint_path: str}

POST /api/v1/sessions/load_from_state
    → body: {checkpoint_path: str}
    ← {session_id: str}
```

**Technology**: FastAPI (for simplicity) or gRPC (for performance)

---

### 2. Training Session Manager

**Responsibilities**:
- Manage lifecycle of TrainingSession objects
- Track client → LoRA → worker mapping
- Dispatch requests to appropriate workers
- Handle LoRA loading/unloading (LRU cache)
- Checkpoint scheduling

**Key Classes**:

```python
@dataclass
class TrainingSession:
    """Represents one client's training session."""
    session_id: str
    client_id: str
    model_name: str
    lora_rank: int
    lora_state_path: Optional[str]  # Path to checkpoint
    worker_id: Optional[int]  # Which worker has this LoRA
    gradient_accumulators: Dict[str, torch.Tensor]  # In-memory state
    optimizer_state: Optional[Dict]
    created_at: datetime
    last_accessed: datetime

class TrainingSessionManager:
    """Manages all training sessions."""

    def __init__(self, workers: List[TrainingWorker], storage: Storage):
        self.sessions: Dict[str, TrainingSession] = {}
        self.workers = workers
        self.storage = storage

    async def create_lora_training_session(
        self, model_name: str, rank: int
    ) -> TrainingSession:
        """Create a new training session with fresh LoRA."""
        session_id = str(uuid.uuid4())
        client_id = generate_client_id()

        session = TrainingSession(
            session_id=session_id,
            client_id=client_id,
            model_name=model_name,
            lora_rank=rank,
            lora_state_path=None,
            worker_id=None,
            gradient_accumulators={},
            optimizer_state=None,
            created_at=datetime.now(),
            last_accessed=datetime.now(),
        )
        self.sessions[session_id] = session
        return session

    async def forward_backward(
        self, session_id: str, datums: List[Datum], loss_fn: str
    ) -> ForwardBackwardResult:
        """Execute forward-backward pass."""
        session = self.sessions[session_id]

        # Assign worker if not assigned
        if session.worker_id is None:
            session.worker_id = self._assign_worker()

        worker = self.workers[session.worker_id]

        # Load LoRA if not loaded
        await self._ensure_lora_loaded(session, worker)

        # Execute forward-backward
        result = await worker.forward_backward(
            session_id=session_id,
            datums=datums,
            loss_fn=loss_fn
        )

        session.last_accessed = datetime.now()
        return result

    async def optim_step(
        self, session_id: str, adam_params: AdamParams
    ) -> OptimStepResult:
        """Apply optimizer step."""
        session = self.sessions[session_id]
        worker = self.workers[session.worker_id]

        result = await worker.optim_step(
            session_id=session_id,
            adam_params=adam_params
        )

        session.last_accessed = datetime.now()
        return result

    async def sample(
        self, session_id: str, prompt: ModelInput,
        sampling_params: SamplingParams, num_samples: int
    ) -> SampleResponse:
        """Generate samples."""
        session = self.sessions[session_id]

        if session.worker_id is None:
            session.worker_id = self._assign_worker()

        worker = self.workers[session.worker_id]
        await self._ensure_lora_loaded(session, worker)

        result = await worker.sample(
            session_id=session_id,
            prompt=prompt,
            sampling_params=sampling_params,
            num_samples=num_samples
        )

        session.last_accessed = datetime.now()
        return result

    async def save_state(self, session_id: str, name: str) -> str:
        """Save checkpoint."""
        session = self.sessions[session_id]
        worker = self.workers[session.worker_id]

        # Get current state from worker
        state = await worker.get_lora_state(session_id)

        # Save to storage
        checkpoint_path = await self.storage.save_checkpoint(
            client_id=session.client_id,
            name=name,
            lora_state=state.lora_parameters,
            optimizer_state=state.optimizer_state,
            gradient_accumulators=state.gradient_accumulators
        )

        session.lora_state_path = checkpoint_path
        return checkpoint_path

    def _assign_worker(self) -> int:
        """Assign a worker (round-robin or load-based)."""
        # Simple round-robin for now
        return len(self.sessions) % len(self.workers)

    async def _ensure_lora_loaded(
        self, session: TrainingSession, worker: TrainingWorker
    ):
        """Ensure LoRA is loaded on worker."""
        if not await worker.has_lora(session.session_id):
            if session.lora_state_path:
                # Load from checkpoint
                state = await self.storage.load_checkpoint(session.lora_state_path)
                await worker.load_lora(session.session_id, state)
            else:
                # Initialize fresh LoRA
                await worker.initialize_lora(
                    session_id=session.session_id,
                    model_name=session.model_name,
                    rank=session.lora_rank
                )
```

---

### 3. Training Worker

**Responsibilities**:
- Load base models (Qwen, Llama, etc.)
- Manage multiple LoRA adapters in memory (LRU eviction)
- Execute forward/backward passes
- Execute sampling (inference)
- Apply optimizer steps
- Serialize/deserialize LoRA state

**Key Classes**:

```python
@dataclass
class LoRAState:
    """State for one LoRA adapter."""
    session_id: str
    model_name: str
    lora_rank: int
    lora_module: peft.LoraModel  # PEFT LoRA wrapper
    optimizer: torch.optim.AdamW
    gradient_accumulators: Dict[str, torch.Tensor]
    loaded_at: datetime

class TrainingWorker:
    """Worker that executes training operations on GPU."""

    def __init__(self, worker_id: int, device: str, storage: Storage):
        self.worker_id = worker_id
        self.device = device  # "cuda:0", "cuda:1", etc.
        self.storage = storage

        # Base models (shared, frozen)
        self.base_models: Dict[str, torch.nn.Module] = {}

        # Active LoRAs (session_id → LoRAState)
        self.loras: Dict[str, LoRAState] = {}

        # LRU cache for eviction
        self.lora_lru: OrderedDict[str, datetime] = OrderedDict()
        self.max_loras_in_memory = 8  # Configurable

    async def initialize_lora(
        self, session_id: str, model_name: str, rank: int
    ):
        """Initialize a fresh LoRA adapter."""
        # Load base model if not loaded
        if model_name not in self.base_models:
            base_model = await self._load_base_model(model_name)
            self.base_models[model_name] = base_model

        base_model = self.base_models[model_name]

        # Create LoRA adapter
        from peft import get_peft_model, LoraConfig, TaskType

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=rank * 2,  # Typical heuristic
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen target modules
        )

        lora_model = get_peft_model(base_model, lora_config)
        lora_model.to(self.device)

        # Initialize optimizer
        optimizer = torch.optim.AdamW(
            lora_model.parameters(),
            lr=1e-4,  # Will be overridden by optim_step params
        )

        lora_state = LoRAState(
            session_id=session_id,
            model_name=model_name,
            lora_rank=rank,
            lora_module=lora_model,
            optimizer=optimizer,
            gradient_accumulators={},
            loaded_at=datetime.now()
        )

        self.loras[session_id] = lora_state
        self._update_lru(session_id)

        # Evict old LoRAs if memory is full
        await self._maybe_evict_loras()

    async def forward_backward(
        self, session_id: str, datums: List[Datum], loss_fn: str
    ) -> ForwardBackwardResult:
        """Execute forward-backward pass."""
        lora_state = self.loras[session_id]
        model = lora_state.lora_module
        model.train()

        loss_fn_outputs = []

        for datum in datums:
            # Prepare inputs
            input_ids = torch.tensor(datum.model_input.to_ints()).unsqueeze(0).to(self.device)

            # Forward pass
            with torch.enable_grad():
                outputs = model(input_ids)
                logits = outputs.logits

                # Compute loss based on loss_fn
                if loss_fn == "cross_entropy":
                    target_tokens = datum.loss_fn_inputs["target_tokens"].to_torch().to(self.device)
                    loss = self._compute_cross_entropy_loss(logits, target_tokens)
                elif loss_fn == "importance_sampling":
                    loss = self._compute_importance_sampling_loss(logits, datum.loss_fn_inputs)
                elif loss_fn == "ppo":
                    loss = self._compute_ppo_loss(logits, datum.loss_fn_inputs)
                else:
                    raise ValueError(f"Unknown loss_fn: {loss_fn}")

                # Backward pass (accumulate gradients)
                loss.backward()

            # Extract outputs
            with torch.no_grad():
                # Compute logprobs for all tokens
                log_probs = torch.log_softmax(logits, dim=-1)
                token_logprobs = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

                loss_fn_outputs.append({
                    "logprobs": token_logprobs.cpu().numpy().tolist(),
                    "loss": loss.item()
                })

        self._update_lru(session_id)

        return ForwardBackwardResult(loss_fn_outputs=loss_fn_outputs)

    async def optim_step(
        self, session_id: str, adam_params: AdamParams
    ) -> OptimStepResult:
        """Apply optimizer step."""
        lora_state = self.loras[session_id]

        # Update optimizer learning rate
        for param_group in lora_state.optimizer.param_groups:
            param_group['lr'] = adam_params.learning_rate
            param_group['betas'] = (adam_params.beta1, adam_params.beta2)
            param_group['eps'] = adam_params.eps
            param_group['weight_decay'] = adam_params.weight_decay

        # Step optimizer
        lora_state.optimizer.step()
        lora_state.optimizer.zero_grad()

        self._update_lru(session_id)

        return OptimStepResult(status="ok")

    async def sample(
        self, session_id: str, prompt: ModelInput,
        sampling_params: SamplingParams, num_samples: int
    ) -> SampleResponse:
        """Generate samples."""
        lora_state = self.loras[session_id]
        model = lora_state.lora_module
        model.eval()

        input_ids = torch.tensor(prompt.to_ints()).unsqueeze(0).to(self.device)

        sequences = []
        for _ in range(num_samples):
            with torch.no_grad():
                # Generate tokens
                generated = model.generate(
                    input_ids,
                    max_new_tokens=sampling_params.max_tokens,
                    temperature=sampling_params.temperature,
                    do_sample=sampling_params.temperature > 0,
                    top_p=sampling_params.top_p,
                    top_k=sampling_params.top_k,
                    pad_token_id=model.config.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True
                )

                # Extract tokens and logprobs
                tokens = generated.sequences[0].cpu().tolist()

                # Compute logprobs from scores
                logprobs = []
                for score, token_id in zip(generated.scores, tokens[len(input_ids[0]):]):
                    log_prob = torch.log_softmax(score[0], dim=-1)[token_id].item()
                    logprobs.append(log_prob)

                sequences.append(Sequence(
                    tokens=tokens[len(input_ids[0]):],  # Remove prompt
                    logprobs=logprobs
                ))

        self._update_lru(session_id)

        return SampleResponse(sequences=sequences)

    async def get_lora_state(self, session_id: str) -> Dict:
        """Get current LoRA state for checkpointing."""
        lora_state = self.loras[session_id]

        return {
            "lora_parameters": lora_state.lora_module.state_dict(),
            "optimizer_state": lora_state.optimizer.state_dict(),
            "gradient_accumulators": lora_state.gradient_accumulators
        }

    async def load_lora(self, session_id: str, state: Dict):
        """Load LoRA from checkpoint."""
        # Similar to initialize_lora, but load from state_dict
        pass

    async def has_lora(self, session_id: str) -> bool:
        """Check if LoRA is loaded."""
        return session_id in self.loras

    def _compute_cross_entropy_loss(
        self, logits: torch.Tensor, target_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Compute cross-entropy loss."""
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = target_tokens.contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        return loss

    def _compute_importance_sampling_loss(
        self, logits: torch.Tensor, loss_fn_inputs: Dict
    ) -> torch.Tensor:
        """Compute importance sampling loss for RL."""
        target_tokens = loss_fn_inputs["target_tokens"].to_torch().to(self.device)
        sampled_logprobs = loss_fn_inputs["logprobs"].to_torch().to(self.device)
        advantages = loss_fn_inputs["advantages"].to_torch().to(self.device)
        mask = loss_fn_inputs["mask"].to_torch().to(self.device)

        # Compute current policy logprobs
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        token_logprobs = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)

        # Importance sampling loss
        loss = -(advantages * token_logprobs * mask).sum() / mask.sum()
        return loss

    def _compute_ppo_loss(
        self, logits: torch.Tensor, loss_fn_inputs: Dict
    ) -> torch.Tensor:
        """Compute PPO loss."""
        # Similar to importance sampling, but with clipped ratio
        # ratio = exp(current_logprob - old_logprob)
        # clipped_ratio = clip(ratio, 1-epsilon, 1+epsilon)
        # loss = -min(ratio * advantage, clipped_ratio * advantage)
        pass

    async def _load_base_model(self, model_name: str) -> torch.nn.Module:
        """Load base model from disk."""
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device
        )
        model.eval()  # Always keep base model in eval mode
        for param in model.parameters():
            param.requires_grad = False  # Freeze base model

        return model

    def _update_lru(self, session_id: str):
        """Update LRU cache."""
        if session_id in self.lora_lru:
            self.lora_lru.move_to_end(session_id)
        else:
            self.lora_lru[session_id] = datetime.now()

    async def _maybe_evict_loras(self):
        """Evict least recently used LoRAs if over capacity."""
        while len(self.loras) > self.max_loras_in_memory:
            # Evict oldest
            oldest_session_id = next(iter(self.lora_lru))

            # Save to storage before evicting
            lora_state = self.loras[oldest_session_id]
            await self.storage.save_checkpoint(
                client_id=oldest_session_id,
                name="autosave",
                lora_state=lora_state.lora_module.state_dict(),
                optimizer_state=lora_state.optimizer.state_dict(),
                gradient_accumulators=lora_state.gradient_accumulators
            )

            # Remove from memory
            del self.loras[oldest_session_id]
            del self.lora_lru[oldest_session_id]
```

---

## API Specification

### REST API (FastAPI)

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

app = FastAPI()

# Request/Response Models

class CreateLoraTrainingRequest(BaseModel):
    model_name: str
    rank: int = 32

class CreateLoraTrainingResponse(BaseModel):
    session_id: str
    client_id: str

class DatumRequest(BaseModel):
    model_input: Dict[str, Any]  # ModelInput serialized
    loss_fn_inputs: Dict[str, Any]

class ForwardBackwardRequest(BaseModel):
    datums: List[DatumRequest]
    loss_fn: str

class ForwardBackwardResponse(BaseModel):
    loss_fn_outputs: List[Dict[str, Any]]

class AdamParamsRequest(BaseModel):
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0

class OptimStepRequest(BaseModel):
    adam_params: AdamParamsRequest

class OptimStepResponse(BaseModel):
    status: str

class SamplingParamsRequest(BaseModel):
    max_tokens: int
    temperature: float = 1.0
    stop: List[str] = []
    top_p: Optional[float] = None
    top_k: Optional[int] = None

class SampleRequest(BaseModel):
    prompt: Dict[str, Any]  # ModelInput serialized
    sampling_params: SamplingParamsRequest
    num_samples: int

class SequenceResponse(BaseModel):
    tokens: List[int]
    logprobs: List[float]

class SampleResponse(BaseModel):
    sequences: List[SequenceResponse]

class SaveStateRequest(BaseModel):
    name: str

class SaveStateResponse(BaseModel):
    checkpoint_path: str

# Endpoints

@app.post("/api/v1/sessions/create_lora_training")
async def create_lora_training(
    request: CreateLoraTrainingRequest
) -> CreateLoraTrainingResponse:
    """Create a new LoRA training session."""
    session = await training_session_manager.create_lora_training_session(
        model_name=request.model_name,
        rank=request.rank
    )
    return CreateLoraTrainingResponse(
        session_id=session.session_id,
        client_id=session.client_id
    )

@app.post("/api/v1/sessions/{session_id}/forward_backward")
async def forward_backward(
    session_id: str,
    request: ForwardBackwardRequest
) -> ForwardBackwardResponse:
    """Execute forward-backward pass."""
    result = await training_session_manager.forward_backward(
        session_id=session_id,
        datums=deserialize_datums(request.datums),
        loss_fn=request.loss_fn
    )
    return ForwardBackwardResponse(
        loss_fn_outputs=result.loss_fn_outputs
    )

@app.post("/api/v1/sessions/{session_id}/optim_step")
async def optim_step(
    session_id: str,
    request: OptimStepRequest
) -> OptimStepResponse:
    """Apply optimizer step."""
    result = await training_session_manager.optim_step(
        session_id=session_id,
        adam_params=deserialize_adam_params(request.adam_params)
    )
    return OptimStepResponse(status="ok")

@app.post("/api/v1/sessions/{session_id}/sample")
async def sample(
    session_id: str,
    request: SampleRequest
) -> SampleResponse:
    """Generate samples."""
    result = await training_session_manager.sample(
        session_id=session_id,
        prompt=deserialize_model_input(request.prompt),
        sampling_params=deserialize_sampling_params(request.sampling_params),
        num_samples=request.num_samples
    )
    return SampleResponse(
        sequences=[
            SequenceResponse(tokens=seq.tokens, logprobs=seq.logprobs)
            for seq in result.sequences
        ]
    )

@app.post("/api/v1/sessions/{session_id}/save_state")
async def save_state(
    session_id: str,
    request: SaveStateRequest
) -> SaveStateResponse:
    """Save checkpoint."""
    checkpoint_path = await training_session_manager.save_state(
        session_id=session_id,
        name=request.name
    )
    return SaveStateResponse(checkpoint_path=checkpoint_path)
```

---

## LoRA Management

### LoRA Lifecycle

```
1. Create Session
   ├─ Generate session_id, client_id
   ├─ Initialize LoraConfig(rank=32)
   └─ Status: Created

2. First Request (forward_backward/sample)
   ├─ Assign to Worker
   ├─ Load base model (if not loaded)
   ├─ Initialize LoRA adapter
   ├─ Initialize AdamW optimizer
   └─ Status: Active

3. Training Iterations
   ├─ forward_backward: Accumulate gradients
   ├─ optim_step: Apply gradients, update LoRA params
   └─ sample: Generate with current LoRA

4. Checkpoint
   ├─ Serialize LoRA state_dict
   ├─ Serialize optimizer state_dict
   ├─ Save to persistent storage
   └─ Store checkpoint_path in session

5. Eviction (LRU)
   ├─ Auto-save to storage
   ├─ Remove from worker memory
   └─ Status: Evicted (can be reloaded)

6. Resume
   ├─ Load checkpoint from storage
   ├─ Restore LoRA state_dict
   ├─ Restore optimizer state_dict
   └─ Status: Active
```

### LoRA Configuration

```python
# Qwen-specific LoRA configuration
from peft import LoraConfig, TaskType

def create_qwen_lora_config(rank: int) -> LoraConfig:
    """Create LoRA config for Qwen models."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=rank * 2,  # Common heuristic: alpha = 2 * rank
        lora_dropout=0.1,
        target_modules=[
            "q_proj",    # Query projection
            "k_proj",    # Key projection
            "v_proj",    # Value projection
            "o_proj",    # Output projection
        ],
        bias="none",
        inference_mode=False
    )
```

### Multi-Client Isolation

**Problem**: Multiple clients training different LoRAs on the same base model.

**Solution**:
1. **Base Model Sharing**: Load base model once, keep frozen
2. **LoRA Isolation**: Each client gets their own LoRA adapter
3. **Session Mapping**: `session_id → LoRA state`
4. **Memory Management**: LRU eviction when worker memory is full
5. **Storage Isolation**: Each client's checkpoints stored separately

**Example**:
```
Worker 0 (GPU 0):
  Base Model: Qwen-7B (frozen, shared)
  LoRAs:
    - session_abc123 (Client A, rank=32)
    - session_def456 (Client B, rank=16)
    - session_ghi789 (Client C, rank=64)

Worker 1 (GPU 1):
  Base Model: Qwen-7B (frozen, shared)
  LoRAs:
    - session_jkl012 (Client D, rank=32)
    - session_mno345 (Client E, rank=32)
```

---

## Training Cycle Implementation

### SFT Training Cycle

```python
# Client code (same as Tinker)
async def train_sft_client():
    # 1. Create session
    response = requests.post(
        "http://api-server/api/v1/sessions/create_lora_training",
        json={"model_name": "Qwen/Qwen2.5-7B", "rank": 32}
    )
    session_id = response.json()["session_id"]

    # 2. Training loop
    for epoch in range(3):
        for batch in dataset:
            # Prepare datums
            datums = [create_datum(ex) for ex in batch]

            # Forward-backward
            response = requests.post(
                f"http://api-server/api/v1/sessions/{session_id}/forward_backward",
                json={"datums": serialize_datums(datums), "loss_fn": "cross_entropy"}
            )

            # Optimizer step
            response = requests.post(
                f"http://api-server/api/v1/sessions/{session_id}/optim_step",
                json={"adam_params": {"learning_rate": 2e-4}}
            )

    # 3. Save
    response = requests.post(
        f"http://api-server/api/v1/sessions/{session_id}/save_state",
        json={"name": "final_model"}
    )
```

### RL Training Cycle

```python
# Client code (same as Tinker)
async def train_rl_client():
    # 1. Create session
    response = requests.post(
        "http://api-server/api/v1/sessions/create_lora_training",
        json={"model_name": "Qwen/Qwen2.5-7B", "rank": 32}
    )
    session_id = response.json()["session_id"]

    # 2. RL loop
    for iteration in range(100):
        # Sample trajectories
        trajectories = []
        for prompt in batch_prompts:
            response = requests.post(
                f"http://api-server/api/v1/sessions/{session_id}/sample",
                json={
                    "prompt": serialize_model_input(prompt),
                    "sampling_params": {"max_tokens": 256, "temperature": 1.0},
                    "num_samples": 16
                }
            )
            sequences = response.json()["sequences"]

            for seq in sequences:
                reward = compute_reward(seq["tokens"])
                trajectories.append({
                    "tokens": seq["tokens"],
                    "logprobs": seq["logprobs"],
                    "reward": reward
                })

        # Compute advantages
        mean_reward = sum(t["reward"] for t in trajectories) / len(trajectories)
        advantages = [t["reward"] - mean_reward for t in trajectories]

        # Create RL datums
        datums = [create_rl_datum(traj, adv) for traj, adv in zip(trajectories, advantages)]

        # Train
        response = requests.post(
            f"http://api-server/api/v1/sessions/{session_id}/forward_backward",
            json={"datums": serialize_datums(datums), "loss_fn": "importance_sampling"}
        )

        response = requests.post(
            f"http://api-server/api/v1/sessions/{session_id}/optim_step",
            json={"adam_params": {"learning_rate": 4e-5}}
        )
```

---

## Kubernetes Deployment

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Kubernetes Cluster                        │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  API Server (Deployment)                               │  │
│  │  • Replicas: 3                                          │  │
│  │  • Service: LoadBalancer                                │  │
│  │  • Resource: CPU-only                                   │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Training Workers (StatefulSet)                         │  │
│  │  • Replicas: 4                                          │  │
│  │  • Resource: 1 GPU per pod                              │  │
│  │  • Affinity: GPU node selector                          │  │
│  │  • PVC: Shared storage for base models                  │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Storage (PVC + S3)                                     │  │
│  │  • Base models: ReadOnlyMany PVC                        │  │
│  │  • Checkpoints: S3-compatible storage                   │  │
│  │  • Logs: PVC                                            │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Kubernetes Manifests

#### 1. API Server Deployment

```yaml
# api-server-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tinker-api-server
  namespace: tinker-system
spec:
  replicas: 3
  selector:
    matchLabels:
      app: tinker-api-server
  template:
    metadata:
      labels:
        app: tinker-api-server
    spec:
      containers:
      - name: api-server
        image: tinker-digital-duplicate/api-server:latest
        ports:
        - containerPort: 8000
        env:
        - name: WORKERS_ENDPOINTS
          value: "tinker-worker-0.tinker-workers:8001,tinker-worker-1.tinker-workers:8001,tinker-worker-2.tinker-workers:8001,tinker-worker-3.tinker-workers:8001"
        - name: STORAGE_BACKEND
          value: "s3"
        - name: S3_BUCKET
          value: "tinker-checkpoints"
        resources:
          requests:
            cpu: "2"
            memory: "4Gi"
          limits:
            cpu: "4"
            memory: "8Gi"
---
apiVersion: v1
kind: Service
metadata:
  name: tinker-api-server
  namespace: tinker-system
spec:
  type: LoadBalancer
  selector:
    app: tinker-api-server
  ports:
  - port: 80
    targetPort: 8000
```

#### 2. Training Worker StatefulSet

```yaml
# training-workers-statefulset.yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: tinker-worker
  namespace: tinker-system
spec:
  serviceName: tinker-workers
  replicas: 4
  selector:
    matchLabels:
      app: tinker-worker
  template:
    metadata:
      labels:
        app: tinker-worker
    spec:
      nodeSelector:
        accelerator: nvidia-gpu
      containers:
      - name: worker
        image: tinker-digital-duplicate/worker:latest
        ports:
        - containerPort: 8001
        env:
        - name: WORKER_ID
          valueFrom:
            fieldRef:
              fieldPath: metadata.name
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        - name: BASE_MODEL_PATH
          value: "/models"
        - name: STORAGE_BACKEND
          value: "s3"
        - name: S3_BUCKET
          value: "tinker-checkpoints"
        resources:
          requests:
            nvidia.com/gpu: 1
            cpu: "8"
            memory: "32Gi"
          limits:
            nvidia.com/gpu: 1
            cpu: "16"
            memory: "64Gi"
        volumeMounts:
        - name: models
          mountPath: /models
          readOnly: true
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: base-models-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: tinker-workers
  namespace: tinker-system
spec:
  clusterIP: None  # Headless service
  selector:
    app: tinker-worker
  ports:
  - port: 8001
```

#### 3. Storage Configuration

```yaml
# storage-pvc.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: base-models-pvc
  namespace: tinker-system
spec:
  accessModes:
  - ReadOnlyMany
  resources:
    requests:
      storage: 100Gi
  storageClassName: nfs
---
# S3-compatible storage (MinIO example)
apiVersion: v1
kind: ConfigMap
metadata:
  name: storage-config
  namespace: tinker-system
data:
  S3_ENDPOINT: "http://minio:9000"
  S3_ACCESS_KEY: "minioadmin"
  S3_SECRET_KEY: "minioadmin"
  S3_BUCKET: "tinker-checkpoints"
```

---

## Storage and State Management

### Storage Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      Storage Layers                           │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Base Models (Read-Only, Shared)                       │  │
│  │  • NFS PVC: ReadOnlyMany                                │  │
│  │  • Mounted to all workers                               │  │
│  │  • Path: /models/Qwen-7B, /models/Llama-3.1-8B         │  │
│  │  • Size: ~100GB per model                               │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  LoRA Checkpoints (Per-Client, Read-Write)             │  │
│  │  • S3-compatible storage (MinIO / AWS S3)               │  │
│  │  • Path: s3://tinker-checkpoints/{client_id}/{name}.pt  │  │
│  │  • Contents:                                            │  │
│  │    - lora_state_dict: LoRA adapter parameters          │  │
│  │    - optimizer_state_dict: AdamW state                 │  │
│  │    - metadata: session_id, model_name, rank            │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Training Logs (Per-Client, Append-Only)               │  │
│  │  • S3-compatible storage                                │  │
│  │  • Path: s3://tinker-logs/{client_id}/training.log     │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Checkpoint Format

```python
# checkpoint.pt structure
{
    "metadata": {
        "session_id": "abc123",
        "client_id": "client_001",
        "model_name": "Qwen/Qwen2.5-7B",
        "lora_rank": 32,
        "created_at": "2025-01-15T10:30:00Z",
        "iteration": 100
    },
    "lora_state_dict": {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": tensor(...),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": tensor(...),
        # ... all LoRA parameters
    },
    "optimizer_state_dict": {
        "state": {
            # AdamW state for each parameter
        },
        "param_groups": [...]
    },
    "gradient_accumulators": {
        # Optional: for gradient accumulation across batches
    }
}
```

### Storage Interface

```python
class Storage(ABC):
    """Abstract storage interface."""

    @abstractmethod
    async def save_checkpoint(
        self, client_id: str, name: str, checkpoint: Dict
    ) -> str:
        """Save checkpoint and return path."""
        pass

    @abstractmethod
    async def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """Load checkpoint from path."""
        pass

    @abstractmethod
    async def list_checkpoints(self, client_id: str) -> List[str]:
        """List all checkpoints for a client."""
        pass

    @abstractmethod
    async def delete_checkpoint(self, checkpoint_path: str):
        """Delete a checkpoint."""
        pass

class S3Storage(Storage):
    """S3-compatible storage implementation."""

    def __init__(self, endpoint: str, bucket: str, access_key: str, secret_key: str):
        import boto3
        self.s3 = boto3.client(
            's3',
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key
        )
        self.bucket = bucket

    async def save_checkpoint(
        self, client_id: str, name: str, checkpoint: Dict
    ) -> str:
        """Save checkpoint to S3."""
        checkpoint_path = f"{client_id}/{name}.pt"

        # Serialize to bytes
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)

        # Upload to S3
        self.s3.put_object(
            Bucket=self.bucket,
            Key=checkpoint_path,
            Body=buffer.getvalue()
        )

        return f"s3://{self.bucket}/{checkpoint_path}"

    async def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """Load checkpoint from S3."""
        # Parse path: s3://bucket/client_id/name.pt
        key = checkpoint_path.replace(f"s3://{self.bucket}/", "")

        # Download from S3
        response = self.s3.get_object(Bucket=self.bucket, Key=key)
        buffer = io.BytesIO(response['Body'].read())

        # Deserialize
        checkpoint = torch.load(buffer)
        return checkpoint
```

---

## Multi-Client Isolation

### Isolation Guarantees

1. **LoRA Parameters**: Each client's LoRA parameters are completely isolated
2. **Gradients**: Gradients are never shared between clients
3. **Optimizer State**: Each client has their own optimizer state
4. **Checkpoints**: Stored in separate S3 paths per client
5. **Memory**: LRU eviction ensures no interference

### Concurrency Handling

**Scenario**: Two clients (A and B) making requests simultaneously.

**Case 1**: Different Workers
```
Client A → Worker 0 (LoRA A)
Client B → Worker 1 (LoRA B)
→ No conflict, fully parallel execution
```

**Case 2**: Same Worker
```
Client A → Worker 0 (LoRA A)
Client B → Worker 0 (LoRA B)
→ Worker processes requests serially (queue)
→ Load LoRA A → Execute → Load LoRA B → Execute
```

**Case 3**: Same Worker, Same LoRA Already Loaded
```
Client A Request 1 → Worker 0 (LoRA A)
Client A Request 2 → Worker 0 (LoRA A)
→ LoRA A already loaded, no reload needed
→ Execute both requests sequentially
```

### Request Queue

```python
class WorkerRequestQueue:
    """Queue requests for a worker."""

    def __init__(self, worker: TrainingWorker):
        self.worker = worker
        self.queue = asyncio.Queue()
        self.task = asyncio.create_task(self._process_queue())

    async def _process_queue(self):
        """Process requests serially."""
        while True:
            request = await self.queue.get()
            try:
                result = await self._execute_request(request)
                request.future.set_result(result)
            except Exception as e:
                request.future.set_exception(e)
            finally:
                self.queue.task_done()

    async def enqueue(self, request: Request) -> Future:
        """Enqueue a request."""
        future = asyncio.Future()
        request.future = future
        await self.queue.put(request)
        return future
```

---

## Implementation Roadmap

### Phase 1: Core Infrastructure (Week 1-2)

1. **API Server**
   - [ ] Implement FastAPI endpoints
   - [ ] Request/response serialization
   - [ ] Basic authentication

2. **Training Worker**
   - [ ] Load Qwen base models
   - [ ] Initialize LoRA adapters (PEFT)
   - [ ] Implement forward_backward (SFT only)
   - [ ] Implement optim_step
   - [ ] Implement sample

3. **Storage**
   - [ ] S3Storage implementation
   - [ ] Checkpoint save/load
   - [ ] Local file system fallback

### Phase 2: Training Session Manager (Week 3)

1. **Session Management**
   - [ ] TrainingSession dataclass
   - [ ] Session creation
   - [ ] Session → Worker mapping
   - [ ] LRU eviction logic

2. **Request Dispatch**
   - [ ] Route requests to workers
   - [ ] LoRA loading/unloading
   - [ ] Worker request queues

### Phase 3: RL Support (Week 4)

1. **Loss Functions**
   - [ ] Importance sampling loss
   - [ ] PPO loss (optional)
   - [ ] Mask-based gradient computation

2. **RL Training Cycle**
   - [ ] Test with math reasoning
   - [ ] Advantage computation
   - [ ] GRPO (group-relative policy optimization)

### Phase 4: Kubernetes Deployment (Week 5)

1. **Containerization**
   - [ ] Dockerfile for API server
   - [ ] Dockerfile for worker (GPU-enabled)
   - [ ] Build and push images

2. **K8s Manifests**
   - [ ] API server deployment
   - [ ] Worker statefulset
   - [ ] Storage PVC + S3 config

3. **Deployment**
   - [ ] Deploy to K8s cluster
   - [ ] Test multi-client isolation
   - [ ] Load testing

### Phase 5: Production Readiness (Week 6)

1. **Monitoring**
   - [ ] Prometheus metrics
   - [ ] Grafana dashboards
   - [ ] Logging (structured)

2. **Error Handling**
   - [ ] Retry logic
   - [ ] Graceful degradation
   - [ ] Checkpoint recovery

3. **Documentation**
   - [ ] API reference
   - [ ] Deployment guide
   - [ ] Client SDK (Python)

---

## Summary

This specification defines a complete system for replicating Tinker's training capabilities:

### Key Components
1. **API Server**: Tinker-compatible REST API
2. **Training Session Manager**: Orchestrates LoRA training lifecycles
3. **Training Worker**: PyTorch + PEFT on GPU
4. **Storage**: S3-compatible checkpoint storage

### Key Features
- **Multi-client isolation**: Each client gets their own LoRA
- **LoRA lifecycle management**: Create, train, checkpoint, resume
- **SFT + RL support**: Cross-entropy and importance sampling losses
- **Kubernetes deployment**: Scalable, fault-tolerant
- **Qwen + LoRA**: Focus on Qwen models with LoRA adapters

### Next Steps
Follow the implementation roadmap to build the system step-by-step. Start with Phase 1 (core infrastructure) and iterate through each phase.
