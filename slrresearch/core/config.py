"""Configuration : lit le .env A LA DEMANDE (pas a l'import) et choisit le modele par role.

Changer de fournisseur = changer UNE ligne du .env :  LLM_PROVIDER=ollama, groq  ou  openai
(openai = toute API distante compatible OpenAI : Mistral, Cerebras, OpenRouter, Gemini, OpenAI...).
Un ROLE peut utiliser un autre fournisseur que les autres : <ROLE>_PROVIDER=openai (ex. WRITER_PROVIDER=openai).
Chaque fournisseur a ses propres modeles, donc rien d'autre a modifier.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from slrresearch.core.errors import ConfigError

PROVIDERS = ("ollama", "groq", "openai")
# Fournisseur d'embeddings, INDEPENDANT du fournisseur LLM :
#   ollama = Ollama local ; openai = toute API distante compatible OpenAI (/v1/embeddings :
#   OpenAI, Mistral, Together, Jina, vLLM, LM Studio...).
EMBEDDING_PROVIDERS = ("ollama", "openai")
# Un modele par ROLE : le juge de fidelite doit pouvoir etre different de l'extracteur.
ROLES = ("screening", "extraction", "judge", "writer", "planner")
# Writer sur un modele gpt-oss chez Groq : le raisonnement compte dans la sortie, dont la limite par defaut
# (1024 tokens) laisse la reponse vide ou coupee. Limite gardee basse a cause du quota de tokens par minute.
GROQ_WRITER_MAX_TOKENS = 2500
GROQ_WRITER_REASONING_EFFORT = "low"


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_embedding_model: str = "nomic-embed-text"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"  # a verifier sur la liste des modeles Groq
    role_models: dict = field(default_factory=dict)  # surcharges pour le fournisseur actif
    timeout_seconds: float = 120.0
    contact_email: str = ""
    openalex_api_key: str = ""
    semantic_scholar_api_key: str = ""
    embedding_provider: str = "ollama"
    embedding_model: str = "text-embedding-3-small"  # utilise seulement avec embedding_provider=openai
    embedding_base_url: str = "https://api.openai.com/v1"  # idem
    embedding_api_key: str = ""  # idem
    # LLM_PROVIDER=openai : API de chat compatible OpenAI (Mistral, Cerebras, OpenRouter...). Pas de valeur par defaut :
    # l'adresse, la cle et le modele sont ceux du fournisseur choisi.
    openai_base_url: str = ""
    openai_api_key: str = ""
    openai_model: str = ""
    role_providers: dict = field(default_factory=dict)  # <ROLE>_PROVIDER : fournisseur propre a un role

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        def get(key: str, default: str = "") -> str:
            return (env.get(key) or default).strip()

        provider = get("LLM_PROVIDER", "ollama").lower()
        if provider not in PROVIDERS:
            raise ConfigError(f"LLM_PROVIDER={provider!r} inconnu ; valeurs possibles : {PROVIDERS}")

        try:
            timeout = float(get("LLM_TIMEOUT", "120"))
        except ValueError as exc:
            raise ConfigError("LLM_TIMEOUT doit etre un nombre (secondes)") from exc

        embedding_provider = get("EMBEDDING_PROVIDER", "ollama").lower()
        if embedding_provider not in EMBEDDING_PROVIDERS:
            raise ConfigError(
                f"EMBEDDING_PROVIDER={embedding_provider!r} inconnu ; valeurs possibles : {EMBEDDING_PROVIDERS}"
            )

        # Fournisseur propre a un role (facultatif) : WRITER_PROVIDER=openai, PLANNER_PROVIDER=openai...
        role_providers = {}
        for role in ROLES:
            value = get(f"{role.upper()}_PROVIDER").lower()
            if value:
                if value not in PROVIDERS:
                    raise ConfigError(f"{role.upper()}_PROVIDER={value!r} inconnu ; valeurs possibles : {PROVIDERS}")
                role_providers[role] = value

        # Surcharges de modele par role, lues pour le fournisseur de CE role :
        #   OLLAMA_MODEL_JUDGE=...   /   GROQ_MODEL_JUDGE=...   /   OPENAI_MODEL_WRITER=...
        role_models = {}
        for role in ROLES:
            value = get(f"{role_providers.get(role, provider).upper()}_MODEL_{role.upper()}")
            if value:
                role_models[role] = value

        return cls(
            llm_provider=provider,
            ollama_base_url=get("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=get("OLLAMA_MODEL", "llama3.1:8b"),
            ollama_embedding_model=get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            groq_api_key=get("GROQ_API_KEY"),
            groq_model=get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            role_models=role_models,
            timeout_seconds=timeout,
            contact_email=get("CONTACT_EMAIL"),
            openalex_api_key=get("OPENALEX_API_KEY"),
            semantic_scholar_api_key=get("SEMANTIC_SCHOLAR_API_KEY"),
            embedding_provider=embedding_provider,
            embedding_model=get("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_base_url=get("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
            embedding_api_key=get("EMBEDDING_API_KEY"),
            openai_base_url=get("OPENAI_BASE_URL"),
            openai_api_key=get("OPENAI_API_KEY"),
            openai_model=get("OPENAI_MODEL"),
            role_providers=role_providers,
        )

    def _model_of(self, provider: str) -> str:
        if provider == "ollama":
            return self.ollama_model
        if provider == "openai":
            return self.openai_model
        return self.groq_model

    @property
    def default_model(self) -> str:
        return self._model_of(self.llm_provider)

    def provider_for(self, role: str) -> str:
        """Fournisseur d'un role : <ROLE>_PROVIDER s'il existe, sinon LLM_PROVIDER."""
        if role not in ROLES:
            raise ConfigError(f"role inconnu : {role!r} ; roles possibles : {ROLES}")
        return self.role_providers.get(role) or self.llm_provider

    def model_for(self, role: str) -> str:
        provider = self.provider_for(role)
        return self.role_models.get(role) or self._model_of(provider)

    @property
    def active_embedding_model(self) -> str:
        """Nom du modele d'embeddings du fournisseur actif."""
        return self.ollama_embedding_model if self.embedding_provider == "ollama" else self.embedding_model

    @property
    def embedding_signature(self) -> str:
        """Identifiant des embeddings pour les empreintes de cache.

        Avec Ollama : le nom du modele seul (comme avant, pour ne pas invalider les caches existants).
        Avec une API distante : « openai:modele ».
        """
        model = self.active_embedding_model
        return model if self.embedding_provider == "ollama" else f"{self.embedding_provider}:{model}"

    @property
    def judge_is_independent(self) -> bool:
        """Vrai si le juge de fidelite n'est pas le meme modele que l'extracteur."""
        return self.model_for("judge") != self.model_for("extraction")


def load_settings(dotenv_path: str | Path = ".env", environ: Mapping[str, str] | None = None) -> Settings:
    """Lit le fichier .env, puis les variables d'environnement (qui ont priorite)."""
    from dotenv import dotenv_values

    values: dict[str, str] = {}
    path = Path(dotenv_path)
    if path.exists():
        values.update({k: v for k, v in dotenv_values(path).items() if v is not None})
    values.update(os.environ if environ is None else environ)
    return Settings.from_env(values)


def build_model(settings: Settings, role: str):
    """Construit le modele LangChain (temperature=0) du fournisseur de ce role.

    Les imports sont faits ICI : les tests et les autres modules n'ont pas besoin
    d'avoir langchain installe tant qu'on ne construit pas de vrai modele.
    """
    name = settings.model_for(role)
    provider = settings.provider_for(role)
    try:
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=name,
                base_url=settings.ollama_base_url,
                temperature=0,
                client_kwargs={"timeout": settings.timeout_seconds},
            )

        if provider == "openai":
            for value, variable in ((settings.openai_base_url, "OPENAI_BASE_URL"), (settings.openai_api_key, "OPENAI_API_KEY"),
                                    (name, "OPENAI_MODEL")):
                if not value:
                    raise ConfigError(f"{variable} manquante dans .env (necessaire avec LLM_PROVIDER=openai)")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=name,
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                temperature=0,
                timeout=settings.timeout_seconds,
            )

        if not settings.groq_api_key:
            raise ConfigError("GROQ_API_KEY manquante dans .env (necessaire avec LLM_PROVIDER=groq)")
        from langchain_groq import ChatGroq

        options = {}
        if role == "writer" and "gpt-oss" in name:
            options = {"max_tokens": GROQ_WRITER_MAX_TOKENS, "reasoning_effort": GROQ_WRITER_REASONING_EFFORT}
        return ChatGroq(
            model=name,
            api_key=settings.groq_api_key,
            temperature=0,
            timeout=settings.timeout_seconds,
            **options,
        )
    except ImportError as exc:
        pkg = {"ollama": "langchain-ollama", "openai": "langchain-openai"}.get(provider, "langchain-groq")
        raise ConfigError(f"paquet manquant : pip install {pkg}") from exc