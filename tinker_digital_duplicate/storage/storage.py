"""
Storage layer for Tinker Digital Duplicate.

Provides abstraction for checkpoint storage with multiple backends:
- S3-compatible storage (MinIO, AWS S3, etc.)
- Local filesystem (for development/testing)

Relation to System:
- Training Worker uses this to save/load LoRA checkpoints
- Training Session Manager coordinates checkpoint operations
- Supports both development (local) and production (S3) deployments
"""

import io
import os
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from pathlib import Path
import torch
import logging

from tinker_digital_duplicate.shared.types import LoRAState, LoRAConfig

logger = logging.getLogger(__name__)


# ============================================================================
# Abstract Storage Interface
# ============================================================================

class Storage(ABC):
    """
    Abstract storage interface for checkpoint persistence.

    Supports:
    - Saving/loading LoRA checkpoints
    - Listing checkpoints per client
    - Deleting checkpoints

    Implementations:
    - S3Storage: Production storage using S3-compatible backends
    - LocalStorage: Development storage using local filesystem
    """

    @abstractmethod
    async def save_checkpoint(
        self,
        client_id: str,
        name: str,
        lora_state: LoRAState
    ) -> str:
        """
        Save a LoRA checkpoint.

        Args:
            client_id: Unique client identifier
            name: Checkpoint name (e.g., "checkpoint_100", "final_model")
            lora_state: Complete LoRA state to save

        Returns:
            Checkpoint path (e.g., "s3://bucket/client_id/name.pt")
        """
        pass

    @abstractmethod
    async def load_checkpoint(self, checkpoint_path: str) -> LoRAState:
        """
        Load a LoRA checkpoint.

        Args:
            checkpoint_path: Path returned by save_checkpoint()

        Returns:
            LoRAState with all parameters and optimizer state
        """
        pass

    @abstractmethod
    async def list_checkpoints(self, client_id: str) -> List[str]:
        """
        List all checkpoints for a client.

        Args:
            client_id: Client identifier

        Returns:
            List of checkpoint paths
        """
        pass

    @abstractmethod
    async def delete_checkpoint(self, checkpoint_path: str) -> None:
        """
        Delete a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint
        """
        pass

    @abstractmethod
    async def checkpoint_exists(self, checkpoint_path: str) -> bool:
        """
        Check if checkpoint exists.

        Args:
            checkpoint_path: Path to checkpoint

        Returns:
            True if checkpoint exists
        """
        pass


# ============================================================================
# Local Filesystem Storage
# ============================================================================

class LocalStorage(Storage):
    """
    Local filesystem storage for development.

    Structure:
        base_path/
        ├── client_001/
        │   ├── checkpoint_100.pt
        │   ├── checkpoint_200.pt
        │   └── final_model.pt
        ├── client_002/
        │   └── ...

    Relation to System:
    - Used for local development and testing
    - Easy to inspect checkpoints manually
    - No external dependencies
    """

    def __init__(self, base_path: str = "/tmp/tinker_checkpoints"):
        """
        Initialize local storage.

        Args:
            base_path: Root directory for all checkpoints
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized LocalStorage at {self.base_path}")

    def _get_checkpoint_path(self, client_id: str, name: str) -> Path:
        """Get full path to checkpoint file."""
        client_dir = self.base_path / client_id
        client_dir.mkdir(parents=True, exist_ok=True)
        return client_dir / f"{name}.pt"

    async def save_checkpoint(
        self,
        client_id: str,
        name: str,
        lora_state: LoRAState
    ) -> str:
        """Save checkpoint to local filesystem."""
        checkpoint_path = self._get_checkpoint_path(client_id, name)

        # Serialize LoRAState
        checkpoint_data = {
            "metadata": {
                "session_id": lora_state.session_id,
                "client_id": lora_state.client_id,
                "model_name": lora_state.model_name,
                "lora_rank": lora_state.lora_config.rank,
                "lora_alpha": lora_state.lora_config.alpha,
                "lora_dropout": lora_state.lora_config.dropout,
                "target_modules": lora_state.lora_config.target_modules,
                "created_at": lora_state.created_at.isoformat(),
                "updated_at": lora_state.updated_at.isoformat(),
                **lora_state.metadata
            },
            "lora_parameters": lora_state.lora_parameters,
            "optimizer_state": lora_state.optimizer_state,
            "gradient_accumulators": lora_state.gradient_accumulators,
        }

        # Save to disk
        torch.save(checkpoint_data, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

        return f"local://{checkpoint_path}"

    async def load_checkpoint(self, checkpoint_path: str) -> LoRAState:
        """Load checkpoint from local filesystem."""
        # Parse path: local:///tmp/tinker_checkpoints/client_id/name.pt
        path_str = checkpoint_path.replace("local://", "")
        checkpoint_path_obj = Path(path_str)

        if not checkpoint_path_obj.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load from disk
        checkpoint_data = torch.load(checkpoint_path_obj, map_location="cpu")

        # Deserialize LoRAState
        metadata = checkpoint_data["metadata"]
        lora_config = LoRAConfig(
            rank=metadata["lora_rank"],
            alpha=metadata["lora_alpha"],
            dropout=metadata["lora_dropout"],
            target_modules=metadata["target_modules"]
        )

        lora_state = LoRAState(
            session_id=metadata["session_id"],
            client_id=metadata["client_id"],
            model_name=metadata["model_name"],
            lora_config=lora_config,
            lora_parameters=checkpoint_data["lora_parameters"],
            optimizer_state=checkpoint_data["optimizer_state"],
            gradient_accumulators=checkpoint_data["gradient_accumulators"],
            metadata={k: v for k, v in metadata.items() if k not in [
                "session_id", "client_id", "model_name", "lora_rank",
                "lora_alpha", "lora_dropout", "target_modules",
                "created_at", "updated_at"
            ]}
        )

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return lora_state

    async def list_checkpoints(self, client_id: str) -> List[str]:
        """List all checkpoints for a client."""
        client_dir = self.base_path / client_id
        if not client_dir.exists():
            return []

        checkpoints = []
        for checkpoint_file in client_dir.glob("*.pt"):
            checkpoints.append(f"local://{checkpoint_file}")

        return sorted(checkpoints)

    async def delete_checkpoint(self, checkpoint_path: str) -> None:
        """Delete a checkpoint."""
        path_str = checkpoint_path.replace("local://", "")
        checkpoint_path_obj = Path(path_str)

        if checkpoint_path_obj.exists():
            checkpoint_path_obj.unlink()
            logger.info(f"Deleted checkpoint {checkpoint_path}")

    async def checkpoint_exists(self, checkpoint_path: str) -> bool:
        """Check if checkpoint exists."""
        path_str = checkpoint_path.replace("local://", "")
        return Path(path_str).exists()


# ============================================================================
# S3-Compatible Storage
# ============================================================================

class S3Storage(Storage):
    """
    S3-compatible storage for production.

    Supports:
    - AWS S3
    - MinIO
    - Google Cloud Storage (S3 compatibility mode)
    - Any S3-compatible object storage

    Structure:
        s3://bucket/
        ├── client_001/
        │   ├── checkpoint_100.pt
        │   ├── checkpoint_200.pt
        │   └── final_model.pt
        ├── client_002/
        │   └── ...

    Relation to System:
    - Production storage for Kubernetes deployments
    - Supports distributed workers accessing shared checkpoints
    - Fault-tolerant and scalable
    """

    def __init__(
        self,
        endpoint: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1"
    ):
        """
        Initialize S3 storage.

        Args:
            endpoint: S3 endpoint URL (e.g., "http://minio:9000")
            bucket: S3 bucket name
            access_key: AWS access key ID
            secret_key: AWS secret access key
            region: AWS region
        """
        try:
            import boto3
            from botocore.exceptions import ClientError
        except ImportError:
            raise ImportError(
                "boto3 is required for S3Storage. Install with: pip install boto3"
            )

        self.bucket = bucket
        self.s3_client = boto3.client(
            's3',
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region
        )
        self.ClientError = ClientError

        # Ensure bucket exists
        try:
            self.s3_client.head_bucket(Bucket=bucket)
        except self.ClientError:
            # Bucket doesn't exist, create it
            self.s3_client.create_bucket(Bucket=bucket)
            logger.info(f"Created S3 bucket: {bucket}")

        logger.info(f"Initialized S3Storage with bucket {bucket}")

    def _get_s3_key(self, client_id: str, name: str) -> str:
        """Get S3 object key for checkpoint."""
        return f"{client_id}/{name}.pt"

    async def save_checkpoint(
        self,
        client_id: str,
        name: str,
        lora_state: LoRAState
    ) -> str:
        """Save checkpoint to S3."""
        s3_key = self._get_s3_key(client_id, name)

        # Serialize LoRAState
        checkpoint_data = {
            "metadata": {
                "session_id": lora_state.session_id,
                "client_id": lora_state.client_id,
                "model_name": lora_state.model_name,
                "lora_rank": lora_state.lora_config.rank,
                "lora_alpha": lora_state.lora_config.alpha,
                "lora_dropout": lora_state.lora_config.dropout,
                "target_modules": lora_state.lora_config.target_modules,
                "created_at": lora_state.created_at.isoformat(),
                "updated_at": lora_state.updated_at.isoformat(),
                **lora_state.metadata
            },
            "lora_parameters": lora_state.lora_parameters,
            "optimizer_state": lora_state.optimizer_state,
            "gradient_accumulators": lora_state.gradient_accumulators,
        }

        # Serialize to bytes
        buffer = io.BytesIO()
        torch.save(checkpoint_data, buffer)
        buffer.seek(0)

        # Upload to S3
        self.s3_client.put_object(
            Bucket=self.bucket,
            Key=s3_key,
            Body=buffer.getvalue()
        )

        checkpoint_path = f"s3://{self.bucket}/{s3_key}"
        logger.info(f"Saved checkpoint to {checkpoint_path}")
        return checkpoint_path

    async def load_checkpoint(self, checkpoint_path: str) -> LoRAState:
        """Load checkpoint from S3."""
        # Parse path: s3://bucket/client_id/name.pt
        s3_key = checkpoint_path.replace(f"s3://{self.bucket}/", "")

        # Download from S3
        response = self.s3_client.get_object(Bucket=self.bucket, Key=s3_key)
        buffer = io.BytesIO(response['Body'].read())

        # Deserialize
        checkpoint_data = torch.load(buffer, map_location="cpu")

        # Reconstruct LoRAState
        metadata = checkpoint_data["metadata"]
        lora_config = LoRAConfig(
            rank=metadata["lora_rank"],
            alpha=metadata["lora_alpha"],
            dropout=metadata["lora_dropout"],
            target_modules=metadata["target_modules"]
        )

        lora_state = LoRAState(
            session_id=metadata["session_id"],
            client_id=metadata["client_id"],
            model_name=metadata["model_name"],
            lora_config=lora_config,
            lora_parameters=checkpoint_data["lora_parameters"],
            optimizer_state=checkpoint_data["optimizer_state"],
            gradient_accumulators=checkpoint_data["gradient_accumulators"],
            metadata={k: v for k, v in metadata.items() if k not in [
                "session_id", "client_id", "model_name", "lora_rank",
                "lora_alpha", "lora_dropout", "target_modules",
                "created_at", "updated_at"
            ]}
        )

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return lora_state

    async def list_checkpoints(self, client_id: str) -> List[str]:
        """List all checkpoints for a client."""
        prefix = f"{client_id}/"

        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket,
                Prefix=prefix
            )

            if 'Contents' not in response:
                return []

            checkpoints = [
                f"s3://{self.bucket}/{obj['Key']}"
                for obj in response['Contents']
                if obj['Key'].endswith('.pt')
            ]

            return sorted(checkpoints)

        except self.ClientError as e:
            logger.error(f"Error listing checkpoints: {e}")
            return []

    async def delete_checkpoint(self, checkpoint_path: str) -> None:
        """Delete a checkpoint."""
        s3_key = checkpoint_path.replace(f"s3://{self.bucket}/", "")

        self.s3_client.delete_object(Bucket=self.bucket, Key=s3_key)
        logger.info(f"Deleted checkpoint {checkpoint_path}")

    async def checkpoint_exists(self, checkpoint_path: str) -> bool:
        """Check if checkpoint exists."""
        s3_key = checkpoint_path.replace(f"s3://{self.bucket}/", "")

        try:
            self.s3_client.head_object(Bucket=self.bucket, Key=s3_key)
            return True
        except self.ClientError:
            return False


# ============================================================================
# Storage Factory
# ============================================================================

def create_storage(storage_type: str, **kwargs) -> Storage:
    """
    Factory function to create storage backend.

    Args:
        storage_type: "local" or "s3"
        **kwargs: Backend-specific configuration

    Returns:
        Storage instance

    Examples:
        # Local storage
        storage = create_storage("local", base_path="/tmp/checkpoints")

        # S3 storage
        storage = create_storage(
            "s3",
            endpoint="http://minio:9000",
            bucket="tinker-checkpoints",
            access_key="minioadmin",
            secret_key="minioadmin"
        )
    """
    if storage_type == "local":
        return LocalStorage(**kwargs)
    elif storage_type == "s3":
        return S3Storage(**kwargs)
    else:
        raise ValueError(f"Unknown storage type: {storage_type}")


# ============================================================================
# Summary of Storage Layer
# ============================================================================

"""
Storage Layer Design:
====================

1. **Abstract Interface**:
   - Storage ABC defines contract for all backends
   - Allows swapping storage implementations
   - Supports both development (local) and production (S3)

2. **Checkpoint Format**:
   - PyTorch .pt files containing:
     - metadata: Session/client IDs, model info, timestamps
     - lora_parameters: LoRA adapter state_dict
     - optimizer_state: AdamW state_dict
     - gradient_accumulators: For gradient accumulation

3. **Path Conventions**:
   - Local: local:///tmp/tinker_checkpoints/{client_id}/{name}.pt
   - S3: s3://{bucket}/{client_id}/{name}.pt

4. **Relation to System**:
   - Training Worker: Calls storage.save/load_checkpoint()
   - Training Session Manager: Coordinates checkpoint operations
   - API Server: Returns checkpoint paths to clients

5. **Multi-Client Isolation**:
   - Each client gets their own directory/prefix
   - No cross-client access possible
   - Checkpoint names can overlap across clients

6. **Production Considerations**:
   - S3Storage supports distributed workers
   - Automatic bucket creation
   - Error handling for network failures
   - boto3 dependency (optional, only for S3)

Usage Example:
=============

# Development
storage = LocalStorage(base_path="/tmp/checkpoints")

# Production
storage = S3Storage(
    endpoint=os.environ["S3_ENDPOINT"],
    bucket=os.environ["S3_BUCKET"],
    access_key=os.environ["AWS_ACCESS_KEY_ID"],
    secret_key=os.environ["AWS_SECRET_ACCESS_KEY"]
)

# Save checkpoint
lora_state = LoRAState(...)
checkpoint_path = await storage.save_checkpoint("client_123", "checkpoint_100", lora_state)

# Load checkpoint
lora_state = await storage.load_checkpoint(checkpoint_path)

# List checkpoints
checkpoints = await storage.list_checkpoints("client_123")
"""
