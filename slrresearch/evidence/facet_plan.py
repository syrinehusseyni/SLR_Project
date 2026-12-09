"""Normalize the protocol's RQ-specific facets into eight reusable extraction targets."""
import hashlib
import json

from slrresearch.core.contract import StageResult
from slrresearch.core.errors import ArtifactNotFound, BudgetExceeded, LLMError, SLRError
from slrresearch.core.schemas.facet_plan import (
    CanonicalFacet, FacetPlanOutcome, FacetPlanSource,
)
from slrresearch.core.schemas.protocol_plan import Protocol
from slrresearch.protocol.common import clean_lines, generate_section

ARTIFACT = "facet_plan"
VERSION = "facet-plan-v1"          # table fixe du sujet de démonstration (18 facettes) : build_facet_plan
GENERIC_VERSION = "facet-plan-v2"  # regroupement proposé par le LLM, vérifié par le programme, validé en G1

# The mapping is explicit because the current protocol's generated labels are duplicated,
# and several descriptions are filed under the wrong label (for example, RQ2's "study type"
# description is actually about risks). It preserves every original ID and description.
_CATEGORY_BY_SOURCE_ID = {
    "F1": "design", "F2": "metrics", "F3": "models", "F4": "data", "F5": "parameters", "F6": "results",
    "F7": "risks_limits", "F8": "metrics", "F9": "models", "F10": "data", "F11": "risks_limits",
    "F12": "results", "F13": "methodology", "F14": "methodology", "F15": "models", "F16": "data",
    "F17": "parameters", "F18": "results",
}

_DEFINITIONS = {
    "design": ("Type et dessin de l'étude", "Dessin de l'étude des auteurs : expérience, comparaison, benchmark ou autre approche.",
               "study design experimental comparative benchmark methodology screening study", True, "design"),
    "metrics": ("Métriques", "Mesures utilisées pour évaluer l'efficacité, la précision ou la fiabilité du screening.",
                "screening evaluation metrics accuracy precision recall F1 sensitivity specificity reliability", True, "findings"),
    "models": ("Modèles et outils", "LLM, modèles et outils de screening évalués ou utilisés, avec leur rôle.",
               "large language model LLM screening model system tool GPT ChatGPT fine-tuned zero-shot", True, "models"),
    "data": ("Données", "Jeux de données, échantillons, tailles et domaines utilisés dans l'étude.",
             "dataset corpus sample size records titles abstracts systematic reviews domain", False, "data"),
    "parameters": ("Paramètres", "Paramètres d'entraînement, de prompting ou de configuration du modèle.",
                   "hyperparameters prompt settings temperature training epochs fine-tuning configuration", False, ""),
    "results": ("Résultats", "Résultats rapportés qui répondent à la question de recherche associée.",
                "results findings screening performance outcomes efficiency errors comparison", True, "findings"),
    "risks_limits": ("Risques et limites", "Risques, biais, faux négatifs et limites rapportés par les auteurs.",
                     "risks limitations bias false negatives hallucination reliability threats screening", True, "limitations"),
    "methodology": ("Méthodologie et pratiques", "Méthodes d'intégration, workflow et recommandations de bonnes pratiques.",
                    "methodology workflow integration implementation human in the loop guidelines best practices screening", True, ""),
}


def protocol_facets_hash(protocol: Protocol) -> str:
    source_payload = [f.model_dump(mode="json") for f in protocol.facets]
    return hashlib.sha256(json.dumps(source_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_facet_plan(protocol: Protocol) -> FacetPlanOutcome:
    source_ids = {facet.id for facet in protocol.facets}
    if source_ids != set(_CATEGORY_BY_SOURCE_ID):
        missing = sorted(set(_CATEGORY_BY_SOURCE_ID) - source_ids)
        unexpected = sorted(source_ids - set(_CATEGORY_BY_SOURCE_ID))
        raise ValueError(f"facettes inattendues pour ce plan (manquantes={missing}, inconnues={unexpected})")

    source_facets = [
        FacetPlanSource(facet_id=f.id, rq_id=f.rq_id, original_label=f.label,
                        original_description=f.description, category=_CATEGORY_BY_SOURCE_ID[f.id])
        for f in protocol.facets
    ]
    definitions = []
    for category, (label, description, query, blocking, reuse_field) in _DEFINITIONS.items():
        sources = [s for s in source_facets if s.category == category]
        definitions.append(CanonicalFacet(
            id=category, label=label, description=description, query_en=query, blocking=blocking,
            reuse_field=reuse_field, source_facet_ids=[s.facet_id for s in sources],
            rq_ids=list(dict.fromkeys(s.rq_id for s in sources)),
        ))

    protocol_hash = protocol_facets_hash(protocol)
    return FacetPlanOutcome(version=VERSION, protocol_sha256=protocol_hash,
        gate_id=f"G1:facet_plan:{protocol_hash[:12]}", source_facets=source_facets, facets=definitions)


# -- plan générique : pour n'importe quel sujet ----------------------------------------------
# Les 8 catégories sont des dimensions d'extraction neutres. Le LLM ne fait que RANGER chaque facette du protocole dans
# une catégorie ; le programme vérifie le rangement, calcule le reste (bloquante, questions, requête anglaise) et
# l'humain valide le plan en G1.
_GENERIC = {
    # catégorie: (libellé, description neutre, mots-clés neutres, champ de fiche réutilisé)
    "design": ("Type et dessin de l'étude", "Dessin de l'étude des auteurs : expérience, comparaison, benchmark ou autre approche.",
               "study design experimental comparative benchmark methodology evaluation", "design"),
    "metrics": ("Métriques", "Mesures utilisées pour évaluer l'approche étudiée (précision, rappel, couverture, coût, fiabilité).",
                "evaluation metrics accuracy precision recall F1 coverage cost reliability", "findings"),
    "models": ("Modèles et outils", "Modèles, méthodes et outils évalués ou utilisés, avec leur rôle.",
               "model system tool method approach LLM GPT fine-tuned zero-shot", "models"),
    "data": ("Données", "Jeux de données, échantillons, tailles et domaines utilisés dans l'étude.",
             "dataset corpus sample size benchmark projects domain", "data"),
    "parameters": ("Paramètres", "Paramètres d'entraînement, de prompting ou de configuration rapportés.",
                   "hyperparameters prompt settings temperature training epochs configuration", ""),
    "results": ("Résultats", "Résultats rapportés qui répondent à la question de recherche associée.",
                "results findings performance outcomes comparison improvement", "findings"),
    "risks_limits": ("Risques et limites", "Risques, biais, erreurs et limites rapportés par les auteurs.",
                     "risks limitations bias errors hallucination reliability threats validity", "limitations"),
    "methodology": ("Méthodologie et pratiques", "Méthodes d'intégration, workflow et recommandations de bonnes pratiques.",
                    "methodology workflow integration implementation guidelines best practices", ""),
}
CATEGORIES = tuple(_GENERIC)
MAX_TOPIC_TERMS = 6


def _topic_terms(protocol: Protocol) -> list[str]:
    """Termes anglais du sujet, pris dans les concepts de recherche déjà validés en G1 (ASCII seulement)."""
    terms: list[str] = []
    for concept in protocol.concepts:
        for term in concept.terms:
            if term.isascii() and term not in terms:
                terms.append(term)
    return terms[:MAX_TOPIC_TERMS]


def build_mapping_prompt(protocol: Protocol) -> str:
    categories = "\n".join(f"- {cid} : {_GENERIC[cid][1]}" for cid in CATEGORIES)
    facets = "\n".join(f"{f.id} | {f.rq_id} | {f.label} | {f.description}" for f in protocol.facets)
    return (
        "Tu prépares l'extraction des données d'une revue systématique de la littérature.\n"
        f"Sujet : {protocol.topic}\n"
        "Voici les facettes du protocole (identifiant | question | étiquette | description) :\n"
        f"{facets}\n\n"
        "Range CHAQUE facette dans UNE catégorie d'extraction, en te fiant à sa DESCRIPTION plus qu'à son étiquette. "
        "Catégories possibles (utilise exactement ces identifiants) :\n"
        f"{categories}\n\n"
        "Format EXACT, une ligne par facette : Fn | catégorie\n"
        "Chaque facette doit apparaître une fois, aucune facette inventée, aucun commentaire.")


def build_mapping_repair_prompt(text: str, error: str) -> str:
    return (
        "Ta réponse précédente ne respecte pas le format demandé.\n"
        f"Problème détecté : {error}\n"
        f"Réponse précédente :\n{text}\n\n"
        f"Corrige-la. Une ligne par facette : Fn | catégorie (catégories : {', '.join(CATEGORIES)}). "
        "Chaque facette une seule fois. Réponds uniquement avec les lignes.")


def parse_mapping(text: str, source_ids: list[str]) -> list[tuple[str, str]]:
    """Lève ValueError. Chaque facette du protocole doit être rangée exactement une fois, dans une catégorie connue."""
    lines = clean_lines(text)
    if not lines:
        raise ValueError("réponse vide")
    seen: dict[str, str] = {}
    for number, line in enumerate(lines, start=1):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"ligne {number} non conforme (attendu : Fn | catégorie) : {line!r}")
        facet_id, category = parts[0].upper(), parts[1].lower().rstrip(".")
        if facet_id not in source_ids:
            raise ValueError(f"ligne {number} : facette inconnue {parts[0]!r}")
        if category not in CATEGORIES:
            raise ValueError(f"ligne {number} : catégorie inconnue {parts[1]!r} (possibles : {', '.join(CATEGORIES)})")
        if facet_id in seen:
            raise ValueError(f"ligne {number} : la facette {facet_id} est rangée deux fois")
        seen[facet_id] = category
    missing = [i for i in source_ids if i not in seen]
    if missing:
        raise ValueError(f"facettes non rangées : {', '.join(missing)}")
    return [(i, seen[i]) for i in source_ids]


def build_generic_plan(protocol: Protocol, mapping: dict[str, str]) -> FacetPlanOutcome:
    """Plan calculé par le programme à partir du rangement. Lève ValueError si le rangement est incomplet ou invalide."""
    source_ids = [f.id for f in protocol.facets]
    if set(mapping) != set(source_ids):
        raise ValueError(f"rangement incomplet (manquantes={sorted(set(source_ids) - set(mapping))}, "
                         f"inconnues={sorted(set(mapping) - set(source_ids))})")
    if any(category not in CATEGORIES for category in mapping.values()):
        raise ValueError("catégorie inconnue dans le rangement")
    source_facets = [FacetPlanSource(facet_id=f.id, rq_id=f.rq_id, original_label=f.label,
                                     original_description=f.description, category=mapping[f.id])
                     for f in protocol.facets]
    blocking_by_source = {f.id: f.blocking for f in protocol.facets}
    topic_terms = " ".join(_topic_terms(protocol))
    definitions = []
    for category in CATEGORIES:
        sources = [s for s in source_facets if s.category == category]
        if not sources:
            continue  # une catégorie sans facette n'est pas extraite : on ne fabrique pas de cible vide
        label, description, keywords, reuse_field = _GENERIC[category]
        definitions.append(CanonicalFacet(
            id=category, label=label, description=description, query_en=f"{keywords} {topic_terms}".strip(),
            blocking=any(blocking_by_source[s.facet_id] for s in sources), reuse_field=reuse_field,
            source_facet_ids=[s.facet_id for s in sources], rq_ids=list(dict.fromkeys(s.rq_id for s in sources))))
    protocol_hash = protocol_facets_hash(protocol)
    return FacetPlanOutcome(version=GENERIC_VERSION, protocol_sha256=protocol_hash,
                            gate_id=f"G1:facet_plan:{protocol_hash[:12]}", source_facets=source_facets, facets=definitions)


class FacetPlanStage:
    """Prepare a reviewable plan; the G1 approval must precede any new LLM calls."""

    name = ARTIFACT

    def run(self, ctx) -> StageResult:
        try:
            protocol = ctx.store.read_artifact("protocol", Protocol)
        except ArtifactNotFound as exc:
            return StageResult(status="failed", message=f"artefact protocol introuvable : {exc}")
        plan = self._existing_plan(ctx, protocol)  # même protocole : on garde le plan déjà soumis à la validation
        if plan is None:
            try:
                plan = self._propose(ctx, protocol)
            except (LLMError, BudgetExceeded) as exc:
                message = f"appel LLM impossible : {exc}"
                ctx.trace.log("facet_plan", "failed", error=message)
                return StageResult(status="failed", message=message)
            except ValueError as exc:
                ctx.trace.log("facet_plan", "failed", error=str(exc))
                return StageResult(status="failed", message=str(exc))
            ctx.store.write_artifact(ARTIFACT, FacetPlanOutcome, plan)
        item = ctx.queue.open_item(
            "G1", "facet_plan", plan.gate_id.split(":", 2)[2],
            f"Valider le regroupement des {len(plan.source_facets)} facettes source en {len(plan.facets)} cibles "
            "d'extraction (le plan est affiché dans cette page). Aucun appel LLM de l'étape 6b ne sera fait avant cette validation.",
        )
        ctx.trace.log("facet_plan", "written", source_facets=len(plan.source_facets), canonical_facets=len(plan.facets), gate=item.id)
        if item.status == "open":
            return StageResult(status="waiting_human", artifact=ARTIFACT, review_items=[item],
                               message="Le plan des facettes attend l'approbation G1.")
        if item.decision != "approved":
            return StageResult(status="failed", artifact=ARTIFACT,
                               message=f"Plan de facettes refusé en G1 : {item.decision}")
        return StageResult(status="done", artifact=ARTIFACT, message="Plan des facettes approuvé; prêt pour l'extraction 6b.")

    @staticmethod
    def _existing_plan(ctx, protocol: Protocol):
        if not ctx.store.exists(ARTIFACT):
            return None
        try:
            existing = ctx.store.read_artifact(ARTIFACT, FacetPlanOutcome)
        except SLRError:
            return None
        return existing if existing.protocol_sha256 == protocol_facets_hash(protocol) else None

    @staticmethod
    def _propose(ctx, protocol: Protocol) -> FacetPlanOutcome:
        """PROPOSE (LLM) -> VALIDATE (programme) -> un seul REPAIR, puis la validation humaine G1."""
        ids = [f.id for f in protocol.facets]
        result = generate_section(ctx.llm("planner"), build_mapping_prompt(protocol),
                                  lambda text: parse_mapping(text, ids), build_mapping_repair_prompt,
                                  trace=ctx.trace, section="facet_plan")
        if result.status == "human_required":
            raise ValueError(f"le regroupement des facettes proposé par le LLM reste invalide après un repair : {result.error}")
        return build_generic_plan(protocol, dict(result.items))