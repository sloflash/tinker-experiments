"""
Training Worker for Tinker Digital Duplicate.

The Training Worker is the core component that executes all training operations:
- Loads base models (Qwen, Llama, etc.)
- Manages multiple LoRA adapters in memory
- Executes forward/backward passes
- Applies optimizer steps
- Generates samples for RL

Relation to System Architecture:
- Workers run as Kubernetes pods with GPU access
- Each worker can handle multiple LoRAs (LRU eviction)
- Workers are stateless (all state in Storage)
- Training Session Manager dispatches requests to workers

Key Design Patterns:
- LoRA multiplexing: Multiple clients share same base model
- LRU eviction: Auto-save and evict least recently used LoRAs
- Async execution: Non-blocking operations for all APIs
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig as PeftLoraConfig, TaskType, PeftModel
from collections import OrderedDict
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging
import asyncio

from tinker_digital_duplicate.shared.types import (
    ModelInput, Datum, SamplingParams, AdamParams, Sequence,
    ForwardBackwardResult, OptimStepResult, SampleResponse,
    LoRAConfig, LoRAState, LossFn, TensorData
)
from tinker_digital_duplicate.storage.storage import Storage

logger = logging.getLogger(__name__)


# ============================================================================
# LoRA State In-Memory Representation
# ============================================================================

class ActiveLoRA:
    """
    Represents an active LoRA adapter loaded in worker memory.

    Contains:
    - PEFT model with LoRA adapter
    - Optimizer (AdamW)
    - Access timestamp (for LRU)
    - Session metadata

    Lifecycle:
    1. Initialize from scratch OR load from checkpoint
    2. Execute training operations (forward/backward, optim_step)
    3. Execute sampling operations
    4. Auto-save on eviction

    Relation to LoRAState:
    - LoRAState is serialized format for storage
    - ActiveLoRA is in-memory format for execution
    """

    def __init__(
        self,
        session_id: str,
        client_id: str,
        model_name: str,
        lora_config: LoRAConfig,
        peft_model: PeftModel,
        optimizer: torch.optim.AdamW,
        device: str
    ):
        self.session_id = session_id
        self.client_id = client_id
        self.model_name = model_name
        self.lora_config = lora_config
        self.peft_model = peft_model
        self.optimizer = optimizer
        self.device = device
        self.loaded_at = datetime.now()
        self.last_accessed = datetime.now()

    def mark_accessed(self):
        """Update last access time for LRU."""
        self.last_accessed = datetime.now()

    def to_lora_state(self) -> LoRAState:
        """Convert to LoRAState for checkpointing."""
        return LoRAState(
            session_id=self.session_id,
            client_id=self.client_id,
            model_name=self.model_name,
            lora_config=self.lora_config,
            lora_parameters=self.peft_model.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            gradient_accumulators={},  # Gradients are transient
            metadata={}
        )

    @staticmethod
    def from_lora_state(
        lora_state: LoRAState,
        base_model: torch.nn.Module,
        device: str
    ) -> "ActiveLoRA":
        """Create ActiveLoRA from saved checkpoint."""
        # Create PEFT config
        peft_config = PeftLoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_state.lora_config.rank,
            lora_alpha=lora_state.lora_config.alpha,
            lora_dropout=lora_state.lora_config.dropout,
            target_modules=lora_state.lora_config.target_modules,
            bias=lora_state.lora_config.bias,
        )

        # Create PEFT model
        peft_model = get_peft_model(base_model, peft_config)
        peft_model.to(device)

        # Load LoRA parameters
        peft_model.load_state_dict(lora_state.lora_parameters, strict=False)

        # Create optimizer
        optimizer = torch.optim.AdamW(peft_model.parameters(), lr=1e-4)

        # Load optimizer state
        optimizer.load_state_dict(lora_state.optimizer_state)

        active_lora = ActiveLoRA(
            session_id=lora_state.session_id,
            client_id=lora_state.client_id,
            model_name=lora_state.model_name,
            lora_config=lora_state.lora_config,
            peft_model=peft_model,
            optimizer=optimizer,
            device=device
        )

        return active_lora


# ============================================================================
# Training Worker
# ============================================================================

class TrainingWorker:
    """
    Training worker that executes all training operations.

    Architecture:
    ┌──────────────────────────────────────┐
    │         TrainingWorker              │
    │  ┌────────────────────────────────┐ │
    │  │  Base Models (Frozen)          │ │
    │  │  - Qwen-7B                     │ │
    │  │  - Llama-3.1-8B                │ │
    │  └────────────────────────────────┘ │
    │  ┌────────────────────────────────┐ │
    │  │  Active LoRAs (In-Memory)      │ │
    │  │  - session_abc → ActiveLoRA    │ │
    │  │  - session_def → ActiveLoRA    │ │
    │  │  - session_ghi → ActiveLoRA    │ │
    │  └────────────────────────────────┘ │
    │  ┌────────────────────────────────┐ │
    │  │  LRU Cache                     │ │
    │  │  Evicts least recently used    │ │
    │  └────────────────────────────────┘ │
    └──────────────────────────────────────┘

    Key Operations:
    - forward_backward: Compute gradients (accumulate)
    - optim_step: Apply gradients (update LoRA params)
    - sample: Generate text (inference only)
    - save_state: Checkpoint LoRA
    - load_state: Restore from checkpoint

    Concurrency:
    - Requests are processed serially per worker
    - Multiple workers can run in parallel
    - Each worker handles multiple LoRAs
    """

    def __init__(
        self,
        worker_id: int,
        device: str,
        storage: Storage,
        base_model_path: str = None,
        max_loras_in_memory: int = 8
    ):
        """
        Initialize training worker.

        Args:
            worker_id: Unique worker identifier
            device: PyTorch device ("cuda:0", "cuda:1", etc.)
            storage: Storage backend for checkpoints
            base_model_path: Path to base models (e.g., "/models")
            max_loras_in_memory: Maximum LoRAs to keep in memory
        """
        self.worker_id = worker_id
        self.device = device
        self.storage = storage
        self.base_model_path = base_model_path
        self.max_loras_in_memory = max_loras_in_memory

        # Base models (shared, frozen)
        self.base_models: Dict[str, torch.nn.Module] = {}
        self.tokenizers: Dict[str, AutoTokenizer] = {}

        # Active LoRAs (session_id → ActiveLoRA)
        self.active_loras: Dict[str, ActiveLoRA] = {}

        # LRU cache for eviction
        self.lora_lru: OrderedDict[str, datetime] = OrderedDict()

        logger.info(f"Initialized TrainingWorker {worker_id} on device {device}")

    # ========================================================================
    # Base Model Management
    # ========================================================================

    async def _load_base_model(self, model_name: str) -> torch.nn.Module:
        """
        Load base model (Qwen, Llama, etc.) in frozen state.

        Base models are:
        - Shared across all LoRAs
        - Frozen (no gradient computation)
        - Kept in eval mode

        Args:
            model_name: HuggingFace model identifier (e.g., "Qwen/Qwen2.5-7B")

        Returns:
            Base model loaded on device
        """
        if model_name in self.base_models:
            return self.base_models[model_name]

        logger.info(f"Loading base model: {model_name}")

        # Determine model path
        if self.base_model_path:
            # Load from local path (K8s PVC)
            model_path = f"{self.base_model_path}/{model_name.split('/')[-1]}"
        else:
            # Load from HuggingFace
            model_path = model_name

        # Load model
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,  # Use bfloat16 for efficiency
            device_map=self.device,
            trust_remote_code=True  # For Qwen
        )

        # Freeze base model
        base_model.eval()
        for param in base_model.parameters():
            param.requires_grad = False

        self.base_models[model_name] = base_model

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        self.tokenizers[model_name] = tokenizer

        logger.info(f"Loaded base model: {model_name}")
        return base_model

    def get_tokenizer(self, model_name: str) -> AutoTokenizer:
        """Get tokenizer for a model."""
        if model_name not in self.tokenizers:
            raise ValueError(f"Model {model_name} not loaded")
        return self.tokenizers[model_name]

    # ========================================================================
    # LoRA Management
    # ========================================================================

    async def initialize_lora(
        self,
        session_id: str,
        client_id: str,
        model_name: str,
        lora_rank: int
    ) -> None:
        """
        Initialize a fresh LoRA adapter.

        Creates:
        - New LoRA adapter with specified rank
        - AdamW optimizer for LoRA parameters
        - Adds to active_loras registry

        Args:
            session_id: Unique session identifier
            client_id: Client identifier
            model_name: Base model to attach LoRA to
            lora_rank: LoRA rank parameter
        """
        logger.info(f"Initializing LoRA for session {session_id} (rank={lora_rank})")

        # Load base model if needed
        base_model = await self._load_base_model(model_name)

        # Create LoRA config
        lora_config = LoRAConfig(
            rank=lora_rank,
            alpha=lora_rank * 2,  # Common heuristic
            dropout=0.1,
            target_modules=self._get_target_modules(model_name),
            bias="none"
        )

        # Create PEFT config
        peft_config = PeftLoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_config.rank,
            lora_alpha=lora_config.alpha,
            lora_dropout=lora_config.dropout,
            target_modules=lora_config.target_modules,
            bias=lora_config.bias,
        )

        # Create PEFT model
        peft_model = get_peft_model(base_model, peft_config)
        peft_model.to(self.device)

        # Create optimizer
        optimizer = torch.optim.AdamW(
            peft_model.parameters(),
            lr=1e-4  # Default, will be overridden by optim_step
        )

        # Create ActiveLoRA
        active_lora = ActiveLoRA(
            session_id=session_id,
            client_id=client_id,
            model_name=model_name,
            lora_config=lora_config,
            peft_model=peft_model,
            optimizer=optimizer,
            device=self.device
        )

        # Add to registry
        self.active_loras[session_id] = active_lora
        self._update_lru(session_id)

        # Evict old LoRAs if needed
        await self._maybe_evict_loras()

        logger.info(f"Initialized LoRA for session {session_id}")

    async def load_lora(self, session_id: str, lora_state: LoRAState) -> None:
        """
        Load LoRA from checkpoint.

        Args:
            session_id: Session identifier
            lora_state: Saved LoRA state
        """
        logger.info(f"Loading LoRA for session {session_id} from checkpoint")

        # Load base model
        base_model = await self._load_base_model(lora_state.model_name)

        # Create ActiveLoRA from state
        active_lora = ActiveLoRA.from_lora_state(lora_state, base_model, self.device)

        # Add to registry
        self.active_loras[session_id] = active_lora
        self._update_lru(session_id)

        # Evict old LoRAs if needed
        await self._maybe_evict_loras()

        logger.info(f"Loaded LoRA for session {session_id}")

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

        Args:
            session_id: Session identifier
            client_id: Client identifier
            model_name: Base model name
            lora_rank: LoRA rank
            checkpoint_path: Optional checkpoint to load from

        Returns:
            ActiveLoRA instance
        """
        if session_id in self.active_loras:
            # Already loaded
            active_lora = self.active_loras[session_id]
            active_lora.mark_accessed()
            self._update_lru(session_id)
            return active_lora

        # Load from checkpoint or initialize
        if checkpoint_path:
            lora_state = await self.storage.load_checkpoint(checkpoint_path)
            await self.load_lora(session_id, lora_state)
        else:
            await self.initialize_lora(session_id, client_id, model_name, lora_rank)

        return self.active_loras[session_id]

    def has_lora(self, session_id: str) -> bool:
        """Check if LoRA is currently loaded."""
        return session_id in self.active_loras

    async def get_lora_state(self, session_id: str) -> LoRAState:
        """
        Get current LoRA state for checkpointing.

        Args:
            session_id: Session identifier

        Returns:
            LoRAState ready for serialization
        """
        if session_id not in self.active_loras:
            raise ValueError(f"LoRA {session_id} not loaded")

        active_lora = self.active_loras[session_id]
        return active_lora.to_lora_state()

    def _get_target_modules(self, model_name: str) -> List[str]:
        """
        Get target modules for LoRA based on model architecture.

        Different models have different module names for attention layers.

        Args:
            model_name: Model identifier

        Returns:
            List of module names to apply LoRA to
        """
        # Qwen models
        if "qwen" in model_name.lower():
            return ["q_proj", "k_proj", "v_proj", "o_proj"]
        # Llama models
        elif "llama" in model_name.lower():
            return ["q_proj", "k_proj", "v_proj", "o_proj"]
        # Default (works for most transformer models)
        else:
            return ["q_proj", "k_proj", "v_proj", "o_proj"]

    def _update_lru(self, session_id: str):
        """Update LRU cache with most recent access."""
        if session_id in self.lora_lru:
            self.lora_lru.move_to_end(session_id)
        else:
            self.lora_lru[session_id] = datetime.now()

    async def _maybe_evict_loras(self):
        """
        Evict least recently used LoRAs if over capacity.

        Eviction process:
        1. Identify LRU LoRA
        2. Auto-save to storage
        3. Remove from memory
        4. Update LRU cache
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

    # ========================================================================
    # Training Operations
    # ========================================================================

    async def forward_backward(
        self,
        session_id: str,
        datums: List[Datum],
        loss_fn: str
    ) -> ForwardBackwardResult:
        """
        Execute forward-backward pass.

        Process:
        1. Get active LoRA
        2. For each datum:
           - Forward pass through model
           - Compute loss based on loss_fn
           - Backward pass (accumulate gradients)
        3. Return loss_fn_outputs

        Args:
            session_id: Session identifier
            datums: List of training examples
            loss_fn: Loss function name ("cross_entropy", "importance_sampling", "ppo")

        Returns:
            ForwardBackwardResult with loss_fn_outputs
        """
        if session_id not in self.active_loras:
            raise ValueError(f"LoRA {session_id} not loaded")

        active_lora = self.active_loras[session_id]
        active_lora.mark_accessed()
        self._update_lru(session_id)

        model = active_lora.peft_model
        model.train()  # Enable gradients for LoRA parameters

        loss_fn_outputs = []

        for datum in datums:
            # Prepare inputs
            input_tokens = datum.model_input.to_ints()
            input_ids = torch.tensor([input_tokens], dtype=torch.long).to(self.device)

            # Forward pass
            with torch.enable_grad():
                outputs = model(input_ids)
                logits = outputs.logits

                # Compute loss based on loss_fn
                if loss_fn == LossFn.CROSS_ENTROPY:
                    loss = self._compute_cross_entropy_loss(logits, datum.loss_fn_inputs)
                elif loss_fn == LossFn.IMPORTANCE_SAMPLING:
                    loss = self._compute_importance_sampling_loss(logits, datum.loss_fn_inputs)
                elif loss_fn == LossFn.PPO:
                    loss = self._compute_ppo_loss(logits, datum.loss_fn_inputs)
                else:
                    raise ValueError(f"Unknown loss_fn: {loss_fn}")

                # Backward pass (accumulate gradients)
                loss.backward()

            # Extract outputs for client
            with torch.no_grad():
                # Compute logprobs for all tokens
                log_probs = F.log_softmax(logits, dim=-1)

                # Get logprobs for target tokens
                if "target_tokens" in datum.loss_fn_inputs:
                    target_tokens = datum.loss_fn_inputs["target_tokens"].to_torch().to(self.device)
                    # Shift for autoregressive modeling
                    shifted_logits = log_probs[:, :-1, :]
                    token_logprobs = shifted_logits.gather(
                        -1,
                        target_tokens.unsqueeze(0).unsqueeze(-1)
                    ).squeeze(-1)

                    loss_fn_outputs.append({
                        "logprobs": token_logprobs.cpu().tolist()[0],
                        "loss": loss.item()
                    })
                else:
                    loss_fn_outputs.append({
                        "loss": loss.item()
                    })

        return ForwardBackwardResult(loss_fn_outputs=loss_fn_outputs)

    async def optim_step(
        self,
        session_id: str,
        adam_params: AdamParams
    ) -> OptimStepResult:
        """
        Apply optimizer step.

        Process:
        1. Get active LoRA
        2. Update optimizer hyperparameters
        3. Step optimizer (apply accumulated gradients)
        4. Zero gradients

        Args:
            session_id: Session identifier
            adam_params: Optimizer parameters

        Returns:
            OptimStepResult
        """
        if session_id not in self.active_loras:
            raise ValueError(f"LoRA {session_id} not loaded")

        active_lora = self.active_loras[session_id]
        active_lora.mark_accessed()
        self._update_lru(session_id)

        optimizer = active_lora.optimizer

        # Update optimizer hyperparameters
        for param_group in optimizer.param_groups:
            param_group['lr'] = adam_params.learning_rate
            param_group['betas'] = (adam_params.beta1, adam_params.beta2)
            param_group['eps'] = adam_params.eps
            param_group['weight_decay'] = adam_params.weight_decay

        # Step optimizer
        optimizer.step()

        # Zero gradients
        optimizer.zero_grad()

        return OptimStepResult(status="ok")

    async def sample(
        self,
        session_id: str,
        prompt: ModelInput,
        sampling_params: SamplingParams,
        num_samples: int
    ) -> SampleResponse:
        """
        Generate samples for RL or evaluation.

        Process:
        1. Get active LoRA
        2. For each sample:
           - Generate tokens using sampling_params
           - Compute logprobs for generated tokens
        3. Return SampleResponse

        Args:
            session_id: Session identifier
            prompt: Input prompt
            sampling_params: Generation parameters
            num_samples: Number of samples to generate

        Returns:
            SampleResponse with generated sequences
        """
        if session_id not in self.active_loras:
            raise ValueError(f"LoRA {session_id} not loaded")

        active_lora = self.active_loras[session_id]
        active_lora.mark_accessed()
        self._update_lru(session_id)

        model = active_lora.peft_model
        model.eval()

        # Prepare input
        input_tokens = prompt.to_ints()
        input_ids = torch.tensor([input_tokens], dtype=torch.long).to(self.device)

        sequences = []

        for _ in range(num_samples):
            with torch.no_grad():
                # Generate tokens
                outputs = model.generate(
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

                # Extract tokens (remove prompt)
                generated_ids = outputs.sequences[0][len(input_ids[0]):]
                tokens = generated_ids.cpu().tolist()

                # Compute logprobs from scores
                logprobs = []
                for score, token_id in zip(outputs.scores, tokens):
                    log_prob_dist = F.log_softmax(score[0], dim=-1)
                    log_prob = log_prob_dist[token_id].item()
                    logprobs.append(log_prob)

                sequences.append(Sequence(tokens=tokens, logprobs=logprobs))

        return SampleResponse(sequences=sequences)

    # ========================================================================
    # Loss Functions
    # ========================================================================

    def _compute_cross_entropy_loss(
        self,
        logits: torch.Tensor,
        loss_fn_inputs: Dict[str, TensorData]
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss for SFT.

        Formula: -log P(target | input)

        Args:
            logits: Model output logits [batch, seq_len, vocab_size]
            loss_fn_inputs: {"target_tokens": TensorData}

        Returns:
            Scalar loss tensor
        """
        target_tokens = loss_fn_inputs["target_tokens"].to_torch().to(self.device)

        # Shift logits and labels for autoregressive modeling
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = target_tokens.contiguous()

        # Compute loss
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        return loss

    def _compute_importance_sampling_loss(
        self,
        logits: torch.Tensor,
        loss_fn_inputs: Dict[str, TensorData]
    ) -> torch.Tensor:
        """
        Compute importance sampling loss for RL.

        Formula: -advantages * log P(action | state)

        Where:
        - advantages = reward - baseline (computed by client)
        - mask = 1 for action tokens, 0 for observation tokens

        Args:
            logits: Model output logits [batch, seq_len, vocab_size]
            loss_fn_inputs: {
                "target_tokens": TensorData,
                "logprobs": TensorData (sampled logprobs),
                "advantages": TensorData,
                "mask": TensorData
            }

        Returns:
            Scalar loss tensor
        """
        target_tokens = loss_fn_inputs["target_tokens"].to_torch().to(self.device)
        advantages = loss_fn_inputs["advantages"].to_torch().to(self.device)
        mask = loss_fn_inputs["mask"].to_torch().to(self.device)

        # Compute current policy logprobs
        shift_logits = logits[:, :-1, :].contiguous()
        log_probs = F.log_softmax(shift_logits, dim=-1)

        token_logprobs = log_probs.gather(
            -1,
            target_tokens.unsqueeze(0).unsqueeze(-1)
        ).squeeze(-1)

        # Importance sampling loss
        # Only compute loss for action tokens (mask == 1)
        loss = -(advantages * token_logprobs.squeeze(0) * mask).sum() / mask.sum()

        return loss

    def _compute_ppo_loss(
        self,
        logits: torch.Tensor,
        loss_fn_inputs: Dict[str, TensorData]
    ) -> torch.Tensor:
        """
        Compute PPO loss for RL.

        Formula: -min(ratio * advantage, clip(ratio, 1-ε, 1+ε) * advantage)

        Where:
        - ratio = exp(log P_new - log P_old)
        - ε = 0.2 (clipping parameter)

        Args:
            logits: Model output logits [batch, seq_len, vocab_size]
            loss_fn_inputs: {
                "target_tokens": TensorData,
                "logprobs": TensorData (old policy logprobs),
                "advantages": TensorData,
                "mask": TensorData
            }

        Returns:
            Scalar loss tensor
        """
        target_tokens = loss_fn_inputs["target_tokens"].to_torch().to(self.device)
        old_logprobs = loss_fn_inputs["logprobs"].to_torch().to(self.device)
        advantages = loss_fn_inputs["advantages"].to_torch().to(self.device)
        mask = loss_fn_inputs["mask"].to_torch().to(self.device)

        # Compute current policy logprobs
        shift_logits = logits[:, :-1, :].contiguous()
        log_probs = F.log_softmax(shift_logits, dim=-1)

        token_logprobs = log_probs.gather(
            -1,
            target_tokens.unsqueeze(0).unsqueeze(-1)
        ).squeeze(-1).squeeze(0)

        # Compute ratio
        ratio = torch.exp(token_logprobs - old_logprobs)

        # Clipped objective
        epsilon = 0.2
        clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)

        # PPO loss
        loss1 = ratio * advantages
        loss2 = clipped_ratio * advantages
        loss = -torch.min(loss1, loss2) * mask
        loss = loss.sum() / mask.sum()

        return loss


# ============================================================================
# Summary
# ============================================================================

"""
Training Worker Design:
======================

1. **Base Model Management**:
   - Load base models once per worker
   - Share across all LoRAs
   - Keep frozen (no gradients)

2. **LoRA Multiplexing**:
   - Each session gets its own LoRA adapter
   - Multiple LoRAs can coexist in memory
   - LRU eviction when memory is full

3. **Training Operations**:
   - forward_backward: Compute and accumulate gradients
   - optim_step: Apply gradients to LoRA parameters
   - sample: Generate text for RL/evaluation

4. **Loss Functions**:
   - Cross-entropy: Standard SFT
   - Importance sampling: Policy gradient for RL
   - PPO: Clipped policy gradient for RL

5. **Concurrency Model**:
   - Async APIs for non-blocking execution
   - Serial processing within worker (no internal parallelism)
   - Multiple workers run in parallel

6. **Memory Management**:
   - Base models: ~15GB for 7B model
   - LoRA adapters: ~100MB each
   - Max 8 LoRAs in memory per worker
   - Auto-save on eviction

7. **Relation to Tinker**:
   - Exact API match for training operations
   - Same loss function semantics
   - Compatible checkpoint format

Usage Example:
=============

# Initialize worker
storage = LocalStorage()
worker = TrainingWorker(
    worker_id=0,
    device="cuda:0",
    storage=storage
)

# Load LoRA
await worker.ensure_lora_loaded(
    session_id="abc123",
    client_id="client_001",
    model_name="Qwen/Qwen2.5-7B",
    lora_rank=32
)

# Forward-backward
result = await worker.forward_backward(
    session_id="abc123",
    datums=[datum1, datum2],
    loss_fn="cross_entropy"
)

# Optimizer step
await worker.optim_step(
    session_id="abc123",
    adam_params=AdamParams(learning_rate=2e-4)
)

# Sample
response = await worker.sample(
    session_id="abc123",
    prompt=ModelInput.from_ints([1, 2, 3]),
    sampling_params=SamplingParams(max_tokens=100, temperature=1.0),
    num_samples=16
)
"""
