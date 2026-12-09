"""Configuration du serveur, en LECTURE SEULE (jamais la valeur d'une clé : seulement « présente » ou « absente »)."""
from dataclasses import dataclass

from slrresearch.core.config import ROLES, Settings

ROLE_LABELS = {"screening": "Screening", "extraction": "Extraction", "judge": "Juge de fidélité",
               "writer": "Rédaction", "planner": "Planification"}


@dataclass
class RoleRow:
    role: str
    label: str
    provider: str
    model: str
    key_present: bool | None   # None = pas de clé nécessaire (Ollama local)


@dataclass
class ConfigView:
    roles: list[RoleRow]
    judge_independent: bool
    embedding_provider: str
    embedding_model: str
    embedding_key_present: bool | None


def _key_present(settings: Settings, provider: str) -> bool | None:
    if provider == "groq":
        return bool(settings.groq_api_key)
    if provider == "openai":
        return bool(settings.openai_api_key and settings.openai_base_url and settings.openai_model)
    return None


def describe(settings: Settings) -> ConfigView:
    rows = []
    for role in ROLES:
        provider = settings.provider_for(role)
        rows.append(RoleRow(role, ROLE_LABELS.get(role, role), provider, settings.model_for(role),
                            _key_present(settings, provider)))
    emb_key = bool(settings.embedding_api_key) if settings.embedding_provider == "openai" else None
    return ConfigView(rows, settings.judge_is_independent, settings.embedding_provider,
                      settings.active_embedding_model, emb_key)