"""All tunable settings in one place. Environment variables override defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
MODELS = ROOT / "models"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
BLOOM_MODEL = os.environ.get("BLOOM_MODEL", "hf.co/RichardErkhov/cmarkea_-_bloomz-7b1-mt-sft-chat-gguf:Q5_K_M")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen3:8b")          # evaluation only, never in the debate path

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STANCE_MODEL = MODELS / "stance"      # fine-tuned DeBERTa-v3 NLI: con / pro / off-topic
QUALITY_MODEL = MODELS / "quality"    # fine-tuned MiniLM cross-encoder: argument quality 0..1

WIKI_API = "https://en.wikipedia.org/w/api.php"
# Wikimedia allows anonymous clients 10 requests/minute, and 200/minute when the User-Agent
# carries contact details (https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits).
# Set WIKI_CONTACT to an email or URL of your own to get the faster tier.
WIKI_CONTACT = os.environ.get("WIKI_CONTACT", "").strip()
USER_AGENT = f"bloom-debater/0.1 ({WIKI_CONTACT or 'local research prototype'}) python-httpx"
WIKI_MIN_INTERVAL = 0.4 if WIKI_CONTACT else 6.5      # seconds between uncached requests

# Retrieval and construction sizes
WIKI_RESULTS_PER_QUERY = 6
MAX_PAGES = 16
CANDIDATES = 400            # passed from hybrid retrieval to the classifiers
THEMES = 3
EVIDENCE_PER_THEME = 4
DRAFTS_PER_THEME = 2
