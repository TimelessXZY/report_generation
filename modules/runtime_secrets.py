"""Load API keys from environment or an ignored, server-local configuration."""
import json
import os
from pathlib import Path

def get_api_key(profile="default"):
    names = {
        "default": ("RG_LLM_API_KEY", "LLM_API_KEY"),
        "legacy": ("RG_LEGACY_LLM_API_KEY", "RG_LLM_API_KEY", "LLM_API_KEY"),
        "demo": ("RG_DEMO_LLM_API_KEY", "LLM_API_KEY"),
    }
    for name in names.get(profile, ()):
        value = os.environ.get(name)
        if value:
            return value
    path = Path(__file__).resolve().parent.parent / ".runtime" / "local_secrets.json"
    if not path.exists():
        return ""
    return str(json.loads(path.read_text(encoding="utf-8")).get(profile, ""))

if __name__ == "__main__":
    import sys
    print(get_api_key(sys.argv[1] if len(sys.argv) > 1 else "default"))
