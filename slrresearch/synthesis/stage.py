"""Étape 9 : synthèse Plan-and-Execute (plan validé, preuves autorisées, citations contrôlées) + porte G6.

PLAN     : le planner (rôle `planner`) propose des thèmes par question ; le programme valide, un replanning, puis plan de secours.
EXECUTE  : un appel du writer (rôle `writer`) par thème, avec les seules preuves autorisées de ce thème.
OBSERVE  : chaque phrase est contrôlée (preuve citée et autorisée, nombres présents dans la preuve, études nommées citées).
DECIDE   : phrase refusée = retirée du texte ; thème sans phrase vérifiée = abstention. Rien n'est exporté avant G6.
RELECTEUR : les phrases listées dans synthesis_exclusions.json sont retirées sans appel LLM ; le texte change, donc G6 aussi.
"""
import hashlib
import json
import time
from pathlib import Path

from pydantic import ValidationError

from slrresearch.core.contract import StageResult
from slrresearch.evidence.facet_matrix import open_matrix_reviews
from slrresearch.core.errors import ArtifactNotFound, BudgetExceeded, LLMError
from slrresearch.core.schemas.documents import DocumentsOutcome
from slrresearch.core.schemas.extraction import ExtractionOutcome
from slrresearch.core.schemas.facet_matrix import FacetMatrixOutcome
from slrresearch.core.schemas.facet_plan import FacetPlanOutcome
from slrresearch.core.schemas.quality import QualityOutcome
from slrresearch.core.schemas.screening import ScreeningOutcome
from slrresearch.core.schemas.search import SearchOutcome
from slrresearch.core.schemas.synthesis import SynthesisOutcome, SynthesisSummary, ThemeResult
from slrresearch.synthesis import planner as planner_mod
from slrresearch.synthesis import writer as writer_mod
from slrresearch.synthesis.citation_check import check_sentences
from slrresearch.synthesis.evidence_pack import build_evidence_pack
from slrresearch.synthesis.exclusions import FILE_NAME as EXCLUSIONS_FILE
from slrresearch.synthesis.exclusions import apply_exclusions, load_exclusions, restore
from slrresearch.synthesis.prisma import build_prisma
from slrresearch.synthesis.report import render_report

ARTIFACT = "synthesis"
VERSION = "synthesis-v1"
PLANNER_ROLE = "planner"
WRITER_ROLE = "writer"
REPAIRS = 1  # un seul second essai par thème, avec la liste des problèmes


def load_prompt(name: str, prompt_dir: Path | None = None) -> str:
    path = prompt_dir / name if prompt_dir else Path("configs/prompts") / name
    return path.read_text(encoding="utf-8")


def load_questions(store) -> tuple[str, dict[str, str]]:
    """(sujet, {RQ1: question}) lus dans l'artefact `questions` ; vide si absent."""
    try:
        data = json.loads(store.artifact_path("questions").read_text(encoding="utf-8"))
        questions = {q["identifier"]: q["question"] for q in data.get("questions", [])
                     if isinstance(q, dict) and "identifier" in q and "question" in q}
        return str(data.get("topic", "")), questions
    except (OSError, ValueError, AttributeError):
        return "", {}


def _digest(material) -> str:
    return hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _cited_papers(themes: list[ThemeResult], items: dict) -> list[str]:
    return sorted({items[e].paper_id for t in themes for s in t.sentences if s.status == "verified" for e in s.evidence_ids})


class SynthesisStage:
    name = ARTIFACT

    def __init__(self, pause: float = 2.1, force: bool = False, prompt_dir: Path | None = None, progress=None,
                 sleep=time.sleep, clock=time.monotonic):
        if pause < 0:
            raise ValueError("pause doit être >= 0")
        self.pause, self.force, self.prompt_dir = pause, force, prompt_dir
        self.progress, self._sleep, self._clock = progress, sleep, clock
        self._last_call = None

    def _pace(self) -> None:
        if self._last_call is not None and self.pause:
            remaining = self.pause - (self._clock() - self._last_call)
            if remaining > 0:
                self._sleep(remaining)

    def _called(self) -> None:
        self._last_call = self._clock()

    @staticmethod
    def _outcome(planner_model, writer_model, plan_fp, plan, prisma, pack, themes, review_item_id, clients) -> SynthesisOutcome:
        items = {item.evidence_id: item for item in pack}
        verified = [s for t in themes for s in t.sentences if s.status == "verified"]
        rejected = [s for t in themes for s in t.sentences if s.status == "rejected"]
        cited = _cited_papers(themes, items)
        count = lambda status: sum(t.status == status for t in themes)
        return SynthesisOutcome(
            version=VERSION, planner_model=planner_model, writer_model=writer_model, plan_fingerprint=plan_fp,
            plan=plan, prisma=prisma, evidence=pack, themes=themes, cited_papers=cited, review_item_id=review_item_id,
            summary=SynthesisSummary(
                themes=len(themes), written=count("written"), partial=count("partial"), abstained=count("abstained"),
                llm_error=count("llm_error"), sentences_verified=len(verified), sentences_rejected=len(rejected),
                cited_papers=len(cited), llm_calls=sum(c.calls for c in clients if c), tokens=sum(c.total_tokens for c in clients if c)))

    def _write_theme(self, client, template, question, title, items, known_ids):
        """Retourne (status, sentences, note). Un second essai est fait si des phrases sont refusées."""
        by_id = {item.evidence_id: item for item in items}
        feedback = None
        best = None
        last_error = ""
        for _ in range(1 + REPAIRS):
            self._pace()
            prompt = writer_mod.build_prompt(template, writer_mod.writer_context(question, title, items, feedback))
            try:
                response = client.call(prompt)
            finally:
                self._called()
            try:
                raw, abstain, reason = writer_mod.parse_writer(response.text)
            except ValueError as exc:  # JSON invalide ou tronqué : un seul nouvel essai, avec le défaut expliqué
                last_error = f"réponse du writer invalide : {exc}"
                feedback = [{"text": "(réponse précédente)", "problems": [last_error + "; renvoyez uniquement du JSON valide"]}]
                continue
            sentences = [] if abstain else check_sentences(raw, by_id, known_ids)
            verified = sum(s.status == "verified" for s in sentences)
            if best is None or verified > best[0]:
                best = (verified, sentences, abstain, reason)
            rejected = [s for s in sentences if s.status == "rejected"]
            if abstain or not rejected:
                break
            feedback = [{"text": s.text, "problems": s.problems} for s in rejected]
        if best is None:
            raise ValueError(last_error)
        verified, sentences, abstain, reason = best
        if verified == 0:
            note = reason or "aucune phrase n'a passé le contrôle des citations"
            return "abstained", sentences, note
        rejected = sum(s.status == "rejected" for s in sentences)
        return ("partial" if rejected else "written"), sentences, ""

    def run(self, ctx) -> StageResult:
        try:
            plan = ctx.store.read_artifact("facet_plan", FacetPlanOutcome)
            matrix = ctx.store.read_artifact("facet_matrix", FacetMatrixOutcome)
            search = ctx.store.read_artifact("search", SearchOutcome)
            screening = ctx.store.read_artifact("screening", ScreeningOutcome)
            documents = ctx.store.read_artifact("documents", DocumentsOutcome)
            extraction = ctx.store.read_artifact("extraction", ExtractionOutcome)
        except ArtifactNotFound as exc:
            return StageResult(status="failed", message=f"artefact requis introuvable : {exc}")
        quality = ctx.store.read_artifact("quality", QualityOutcome) if ctx.store.exists("quality") else None
        if matrix.plan_hash != plan.protocol_sha256:
            return StageResult(status="failed", message="la matrice ne correspond pas au plan de facettes")
        pending = open_matrix_reviews(ctx.queue)
        if pending:
            return StageResult(status="waiting_human", review_items=pending,
                               message=f"{len(pending)} facette(s) bloquante(s) manquante(s) attendent une décision (porte G5)")
        pack = build_evidence_pack(matrix, plan)
        if not pack:
            return StageResult(status="failed", message="aucune preuve acceptée : rien à synthétiser")
        try:
            planner_template = load_prompt(planner_mod.PROMPT_NAME, self.prompt_dir)
            writer_template = load_prompt(writer_mod.PROMPT_NAME, self.prompt_dir)
        except OSError as exc:
            return StageResult(status="failed", message=f"prompt de synthèse introuvable : {exc}")
        try:
            exclusions = load_exclusions(ctx.store.run_dir)  # avant tout appel : un fichier mal formé ne coûte rien
        except ValueError as exc:
            return StageResult(status="failed", message=str(exc))

        topic, questions = load_questions(ctx.store)
        planner_model, writer_model = ctx.settings.model_for(PLANNER_ROLE), ctx.settings.model_for(WRITER_ROLE)
        prisma = build_prisma(search, screening, documents, extraction, quality)
        prior = None
        if not self.force and ctx.store.exists(ARTIFACT):
            try:
                prior = ctx.store.read_artifact(ARTIFACT, SynthesisOutcome)
            except Exception:
                prior = None

        context = planner_mod.planner_context(plan, questions, pack)
        plan_fp = _digest([VERSION, planner_model, planner_template, context])
        planner_client = writer_client = None
        try:
            if prior and prior.plan_fingerprint == plan_fp and prior.plan.source == "llm":
                synth_plan = prior.plan
            else:
                planner_client = ctx.llm(PLANNER_ROLE)
                synth_plan = planner_mod.make_plan(planner_client, planner_template, plan, questions, pack,
                                                   sleep=self._sleep, pause=self.pause)
                self._called()
        except BudgetExceeded as exc:
            return StageResult(status="failed", message=f"budget épuisé pendant la planification : {exc}")
        ctx.trace.log("synthesis", "planned", source=synth_plan.source, notes=synth_plan.notes)

        reusable = {}
        if prior and prior.writer_model == writer_model:
            reusable = {(t.rq_id, t.title): restore(t) for t in prior.themes if t.status != "llm_error" and t.fingerprint}
        known_ids = {paper.paper_id for paper in matrix.papers}
        todo = [(section, theme) for section in synth_plan.sections for theme in section.themes]
        themes: list[ThemeResult] = []
        budget_stop = ""
        for index, (section, theme) in enumerate(todo, start=1):
            question = questions.get(section.rq_id, section.question)
            items = [i for i in pack if i.rq_id == section.rq_id and i.facet_id in theme.facet_ids]
            fp = _digest([VERSION, writer_model, writer_template, question, theme.title,
                          [i.model_dump() for i in items]])
            cached = reusable.get((section.rq_id, theme.title))
            if cached is not None and cached.fingerprint == fp:
                result = cached
            elif not items:
                result = ThemeResult(rq_id=section.rq_id, title=theme.title, facet_ids=theme.facet_ids,
                                     status="abstained", fingerprint=fp, note="aucune preuve acceptée pour ce thème")
            elif budget_stop:
                result = ThemeResult(rq_id=section.rq_id, title=theme.title, facet_ids=theme.facet_ids,
                                     status="llm_error", fingerprint=fp, note=budget_stop)
            else:
                try:
                    writer_client = writer_client or ctx.llm(WRITER_ROLE)
                    status, sentences, note = self._write_theme(writer_client, writer_template, question,
                                                                theme.title, items, known_ids)
                    result = ThemeResult(rq_id=section.rq_id, title=theme.title, facet_ids=theme.facet_ids,
                                         status=status, fingerprint=fp, sentences=sentences, note=note)
                except BudgetExceeded as exc:
                    budget_stop = str(exc)
                    result = ThemeResult(rq_id=section.rq_id, title=theme.title, facet_ids=theme.facet_ids,
                                         status="llm_error", fingerprint=fp, note=budget_stop)
                except (LLMError, ValueError, ValidationError) as exc:
                    result = ThemeResult(rq_id=section.rq_id, title=theme.title, facet_ids=theme.facet_ids,
                                         status="llm_error", fingerprint=fp, note=str(exc))
            themes.append(result)
            ctx.store.write_artifact(ARTIFACT, SynthesisOutcome, self._outcome(
                planner_model, writer_model, plan_fp, synth_plan, prisma, pack, themes, "",
                [planner_client, writer_client]))
            ctx.trace.log("synthesis", "theme_done", rq_id=section.rq_id, theme=theme.title, status=result.status)
            if self.progress:
                self.progress(index, len(todo), f"{section.rq_id} · {theme.title}", result.status)

        outcome = self._outcome(planner_model, writer_model, plan_fp, synth_plan, prisma, pack, themes, "",
                                [planner_client, writer_client])
        s = outcome.summary
        if s.llm_error:
            ctx.store.write_artifact(ARTIFACT, SynthesisOutcome, outcome)
            partial = render_report(outcome, topic, questions, {p.id: p for p in search.papers}, matrix=matrix, plan=plan,
                                    quality=quality, banner=(f"> BROUILLON INCOMPLET : {s.llm_error} thème(s) en erreur. "
                                                             "Relancer la même commande ; aucune revue G6 n'est ouverte."))
            (ctx.store.run_dir / "report_draft.md").write_text(partial, encoding="utf-8")
            return StageResult(status="failed", artifact=ARTIFACT, message=(
                f"{s.llm_error} thèmes en erreur LLM ou budget; relancez la même commande (les thèmes faits sont gardés)."))
        themes, removed, unmatched = apply_exclusions(themes, exclusions)
        if unmatched:
            return StageResult(status="failed", artifact=ARTIFACT, message=(
                f"{EXCLUSIONS_FILE} : aucune phrase ne contient : " + " | ".join(unmatched)
                + ". Corrigez le fichier; aucune revue G6 n'est ouverte."))
        if removed:
            outcome = self._outcome(planner_model, writer_model, plan_fp, synth_plan, prisma, pack, themes, "",
                                    [planner_client, writer_client])
            s = outcome.summary
            ctx.trace.log("synthesis", "reviewer_removed", count=len(removed), sentences=removed)
        if s.sentences_verified == 0:
            ctx.store.write_artifact(ARTIFACT, SynthesisOutcome, outcome)
            return StageResult(status="failed", artifact=ARTIFACT, message="aucune phrase n'a passé le contrôle des citations; rien à relire")

        digest = _digest([[t.rq_id, t.title, t.status, [[x.text, x.evidence_ids] for x in t.sentences if x.status == "verified"]]
                          for t in themes])[:12]
        reason = (f"Relire la synthèse (report_draft.md) : {s.sentences_verified} phrases vérifiées, {s.written + s.partial} thèmes "
                  f"rédigés, {s.abstained} abstentions, {s.sentences_rejected} phrases refusées. "
                  "Contrôler chaque phrase contre sa citation : « vérifiée » ne veut pas dire « vraie ».")
        if removed:
            reason += f" Dont {len(removed)} phrases retirées par le relecteur."
        if quality is not None and quality.summary.human_review:
            reason += f" Attention : {quality.summary.human_review} critères qualité attendent encore leur revue G4."
        item = ctx.queue.open_item("G6", "synthesis", digest, reason)
        outcome = outcome.model_copy(update={"review_item_id": item.id})
        ctx.store.write_artifact(ARTIFACT, SynthesisOutcome, outcome)
        papers_by_id = {paper.id: paper for paper in search.papers}
        approved = item.status == "closed" and item.decision == "approved"
        text = render_report(outcome, topic, questions, papers_by_id, matrix=matrix, plan=plan, quality=quality,
                             draft=not approved)
        draft_path = ctx.store.run_dir / "report_draft.md"
        draft_path.write_text(text, encoding="utf-8")
        ctx.trace.log("synthesis", "written", **s.model_dump(), review_item=item.id)
        if item.status == "open":
            return StageResult(status="waiting_human", artifact=ARTIFACT, review_items=[item],
                               message="synthèse écrite; revue G6 requise avant export")
        if not approved:
            return StageResult(status="failed", artifact=ARTIFACT, message=(
                f"synthèse rejetée en G6 par {item.decided_by}; aucun export. Relancez avec --force pour réécrire."))
        (ctx.store.run_dir / "report.md").write_text(text, encoding="utf-8")
        return StageResult(status="done", artifact=ARTIFACT, message="synthèse approuvée en G6; rapport exporté dans report.md")