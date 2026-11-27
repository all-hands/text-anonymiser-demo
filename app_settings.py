from __future__ import annotations

import re
from dataclasses import dataclass

from anonymizer.compliance import ComplianceOptions
from anonymizer.pipeline import ProtectionLevel
from anonymizer.run_config import RunConfig


@dataclass(frozen=True)
class UIOptions:
    model_label: str = ""
    top_n: int = 10
    build_key: bool = False
    whitelist: frozenset[str] = frozenset()
    gen_provenance: bool = False
    gen_ropa: bool = False
    institution: str = "Unknown Institution"
    controller_address: str = ""
    dpo_contact: str = ""
    responsible_party: str = ""

    def compliance_options(self) -> ComplianceOptions:
        return ComplianceOptions(
            provenance=self.gen_provenance,
            ropa=self.gen_ropa,
            institution=self.institution,
            controller_address=self.controller_address,
            dpo_contact=self.dpo_contact,
        )


@dataclass(frozen=True)
class SidebarSettings:
    run: RunConfig
    ui: UIOptions


def parse_whitelist(text: str) -> frozenset[str]:
    return frozenset(w.strip().lower() for w in re.split(r"[,\n]+", text) if w.strip())


def llm_destination(
    llm_provider: str | None, *, demo_mode: bool, ollama_url: str
) -> str | None:
    if llm_provider == "claude":
        return "Anthropic's API (a third party)"
    if llm_provider == "ollama" and demo_mode:
        return "a built-in simulator inside this app (no network call)"
    if llm_provider == "ollama":
        return f"the Ollama server this app is configured with (`{ollama_url}`)"
    return None


def privacy_caption(
    level: ProtectionLevel,
    llm_provider: str | None,
    *,
    demo_mode: bool,
    ollama_url: str,
) -> str:
    local = (
        "Processing runs on the **server hosting this app**; your text does not "
        "go to any external service at this level."
    )
    destination = llm_destination(llm_provider, demo_mode=demo_mode, ollama_url=ollama_url)
    if level == ProtectionLevel.REDACT or destination is None:
        return local
    sending = f"**redacted** text (not guaranteed anonymous) is sent to {destination}"
    if level == ProtectionLevel.FLAG:
        return (
            "Processing runs on the **server hosting this app**. For risk "
            f"scoring, {sending}."
        )
    if level == ProtectionLevel.PARAPHRASE:
        return (
            "Processing runs on the **server hosting this app**. To rewrite "
            f"comments in a neutral voice, {sending}."
        )
    return (
        "Processing runs on the **server hosting this app**. For thematic "
        f"aggregation, comments (after redaction) are sent to {destination}."
    )
