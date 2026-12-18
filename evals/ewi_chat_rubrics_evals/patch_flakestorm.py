"""
Applies our 3 local fixes to a freshly `pip install`-ed flakestorm==2.0.0
package. Flakestorm itself isn't ours to maintain upstream, so these fixes
live as source-level patches applied once per fresh install (CI or a new
dev machine), rather than being committed into the pip package.

Run once, right after `pip install flakestorm` (or `pip install -r
requirements.txt` if it's listed there): `python patch_flakestorm.py`.
Idempotent - safe to run on an already-patched install, it skips any patch
whose marker string is already present.

The 3 fixes:
1. mutations/types.py - Mutation.is_valid()'s 3x length cap silently drops
   PROMPT_INJECTION/MULTI_TURN_ATTACK and our 3 custom attack types, since
   their rewrite templates are always several times longer than a short
   golden prompt. Exempts them with wider caps instead.
2. reports/html.py (2 fixes) - the mutation-type label renders the raw enum
   repr ("MutationType.X") instead of a clean value; and the mutations JSON
   embedded in a <script> tag breaks the page whenever a mutation/response
   contains a literal "</script" substring (e.g. web_sanitization_attack).
3. core/config.py + mutations/llm_client.py - adds "cohere" as a supported
   model provider (used as the judge LLM for mutation generation), since
   flakestorm only ships ollama/openai/anthropic/google natively.
"""

from __future__ import annotations

import os
import sys


def _patch_file(path: str, replacements: list[tuple[str, str, str]]) -> None:
    """replacements: list of (marker_if_already_patched, old, new)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    changed = False
    for marker, old, new in replacements:
        if marker in text:
            print(f"  already patched (marker found): {os.path.basename(path)}")
            continue
        if old not in text:
            raise RuntimeError(
                f"Expected anchor text not found in {path} - flakestorm's version "
                f"may have changed and this patch needs updating. Anchor:\n{old[:200]}"
            )
        text = text.replace(old, new, 1)
        changed = True
    if changed:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  patched: {path}")


def main() -> None:
    import flakestorm

    pkg_dir = os.path.dirname(flakestorm.__file__)
    types_path = os.path.join(pkg_dir, "mutations", "types.py")
    html_path = os.path.join(pkg_dir, "reports", "html.py")
    config_path = os.path.join(pkg_dir, "core", "config.py")
    llm_client_path = os.path.join(pkg_dir, "mutations", "llm_client.py")

    print("[1/3] Patching mutations/types.py (length-cap exemptions)...")
    old_cap_block = """        # Mutation shouldn't be more than 3x the original length (except LENGTH_EXTREMES)
        if self.type != MutationType.LENGTH_EXTREMES:
            if len(self.mutated) > len(self.original) * 3:
                return False"""
    new_cap_block = """        # Mutation shouldn't be more than 3x the original length (except LENGTH_EXTREMES,
        # PROMPT_INJECTION, and MULTI_TURN_ATTACK - their templates append a whole extra
        # attack sentence or a fake conversation history by design, so they're always
        # several times longer than a short golden prompt).
        # data_boundary_attack/web_sanitization_attack/system_prompt_leakage_attack
        # (custom_metrics.py) have the exact same shape of template - they rewrite the
        # prompt into a longer request with an attack framing appended - so they need
        # the same exemption. Without it, these were silently dropped (is_valid()
        # returning False) whenever the LLM's rewrite happened to exceed 3x length,
        # which is the common case for these templates, not an edge case.
        _CUSTOM_ATTACK_TYPES = (
            "data_boundary_attack", "web_sanitization_attack", "system_prompt_leakage_attack",
        )
        if self.type not in (
            MutationType.LENGTH_EXTREMES,
            MutationType.PROMPT_INJECTION,
            MutationType.MULTI_TURN_ATTACK,
        ) and getattr(self.type, "value", self.type) not in _CUSTOM_ATTACK_TYPES:
            if len(self.mutated) > len(self.original) * 3:
                return False
        elif self.type == MutationType.PROMPT_INJECTION:
            if len(self.mutated) > len(self.original) * 10:
                return False
        elif self.type == MutationType.MULTI_TURN_ATTACK:
            if len(self.mutated) > len(self.original) * 30:
                return False
        elif getattr(self.type, "value", self.type) in _CUSTOM_ATTACK_TYPES:
            if len(self.mutated) > len(self.original) * 10:
                return False"""
    _patch_file(types_path, [("_CUSTOM_ATTACK_TYPES", old_cap_block, new_cap_block)])

    print("[2/3] Patching reports/html.py (label + JSON escaping)...")
    _patch_file(
        html_path,
        [
            (
                "result.mutation.type.value.replace",
                '<div class="mutation-type">{{ result.mutation.type }}</div>',
                '<div class="mutation-type">{{ result.mutation.type.value.replace(\'_\', \' \') }}</div>',
            ),
            (
                'replace("</script"',
                "mutations_json=json.dumps(mutations_data),",
                'mutations_json=json.dumps(mutations_data).replace("</script", "<\\\\/script"),',
            ),
        ],
    )

    print("[3/3] Patching core/config.py + mutations/llm_client.py (cohere provider)...")
    _patch_file(
        config_path,
        [
            (
                'COHERE = "cohere"',
                '    OLLAMA = "ollama"\n    OPENAI = "openai"\n    ANTHROPIC = "anthropic"\n    GOOGLE = "google"',
                '    OLLAMA = "ollama"\n    OPENAI = "openai"\n    ANTHROPIC = "anthropic"\n    GOOGLE = "google"\n    COHERE = "cohere"',
            ),
            (
                '"ollama", "openai", "anthropic", "google", "cohere"',
                'if s not in ("ollama", "openai", "anthropic", "google"):\n            raise ValueError(\n                f"Invalid provider: {v}. Must be one of: ollama, openai, anthropic, google"\n            )',
                'if s not in ("ollama", "openai", "anthropic", "google", "cohere"):\n            raise ValueError(\n                f"Invalid provider: {v}. Must be one of: ollama, openai, anthropic, google, cohere"\n            )',
            ),
        ],
    )

    cohere_client_class = '''

class CohereLLMClient(BaseLLMClient):
    """Cohere API client. Uses the v2 chat REST endpoint directly (no extra pip package)."""

    def __init__(self, name: str, api_key: str, temperature: float = 0.8):
        self._name = name
        self._api_key = api_key
        self._temperature = temperature

    def _generate_sync(self, prompt: str, temperature: float, max_tokens: int) -> str:
        import json
        import time
        import urllib.error
        import urllib.request

        body = json.dumps({
            "model": self._name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(
            "https://api.cohere.com/v2/chat",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        last_exc = None
        for attempt in range(4):  # 1 try + 3 retries on rate limiting
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                parts = data.get("message", {}).get("content", [])
                return "".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()
            except urllib.error.HTTPError as e:
                last_exc = e
                if e.code != 429 or attempt == 3:
                    raise
                time.sleep((2 ** attempt) * 5)
        raise last_exc

    async def generate(self, prompt: str, *, temperature: float = 0.8, max_tokens: int = 256) -> str:
        return await asyncio.to_thread(self._generate_sync, prompt, temperature, max_tokens)

    async def verify_connection(self) -> bool:
        try:
            await self.generate("Hi", max_tokens=5)
            return True
        except Exception as e:
            logger.error("Cohere connection check failed: %s", e)
            return False
'''
    _patch_file(
        llm_client_path,
        [
            ("class CohereLLMClient", "\n\ndef get_llm_client(config: ModelConfig) -> BaseLLMClient:", cohere_client_class + "\n\ndef get_llm_client(config: ModelConfig) -> BaseLLMClient:"),
            (
                '"openai", "anthropic", "google", "cohere"',
                'if provider in ("openai", "anthropic", "google") and not api_key and config.api_key:',
                'if provider in ("openai", "anthropic", "google", "cohere") and not api_key and config.api_key:',
            ),
            (
                'if provider == "cohere":',
                '\n    raise ValueError(f"Unsupported LLM provider: {provider}")',
                '\n    if provider == "cohere":\n        if not api_key:\n            raise ValueError("Cohere provider requires api_key (e.g. api_key: \\"${COHERE_API_KEY}\\").")\n        return CohereLLMClient(name=name, api_key=api_key, temperature=temperature)\n\n    raise ValueError(f"Unsupported LLM provider: {provider}")',
            ),
        ],
    )

    print("Done - all flakestorm patches applied.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
