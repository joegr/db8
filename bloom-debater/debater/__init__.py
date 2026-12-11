"""Once the embedding model is cached, stay off the network: nothing here needs the Hugging Face Hub."""
import os
from pathlib import Path

_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
if (_hub / "models--sentence-transformers--all-MiniLM-L6-v2").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
