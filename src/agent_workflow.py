"""Agentic workflow coordinating symbolic graph verification, neural retrieval, and response synthesis."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set
from .ontology_kg import SymbolicKnowledgeGraph, VerificationResult
from .neural_retriever import NeuralEvidenceRetriever


@dataclass
class AgentResponse:
    query: str
    selected_goal: str
    symbolic_verification: VerificationResult
    retrieved_passages: List[Dict[str, object]]
    answer: str
    grounded_ratio: float


class NeuroSymbolicAgent:
    """Multi-step agent: (1) Intent/Goal mapping -> (2) Symbolic check -> (3) Neural retrieval -> (4) Synthesis."""

    def __init__(self, kg: SymbolicKnowledgeGraph, retriever: NeuralEvidenceRetriever) -> None:
        self.kg = kg
        self.retriever = retriever

    def _infer_goal(self, query: str) -> str:
        q = query.lower()
        if "agent" in q or "plan" in q:
            return "AgenticPlanning"
        if "ontology" in q or "description logic" in q:
            return "DL_Ontologies"
        if "uplift" in q or "causal" in q:
            return "UpliftModeling"
        if "dialect" in q or "imbalance" in q or "nlp" in q:
            return "DialectNLP"
        return "DL_Ontologies"

    def run(
        self,
        query: str,
        completed_topics: Optional[Set[str]] = None,
        require_symbolic_guard: bool = True,
        top_k: int = 2,
    ) -> AgentResponse:
        completed = completed_topics if completed_topics is not None else {"FirstOrderLogic"}
        goal = self._infer_goal(query)

        # Step 1 & 2: Symbolic KG lookup + rule verification
        verification = self.kg.verify_plan(
            goal_node=goal,
            completed_topics=completed,
            require_symbolic_guard=require_symbolic_guard,
        )

        # Step 3: Neural retrieval grounded in query + symbolic context
        expanded_query = f"{query} {' '.join(verification.matched_nodes)}"
        passages = self.retriever.retrieve(expanded_query, top_k=top_k)

        # Step 4: Synthesize structured neuro-symbolic response
        evidence_lines = [f"- [{p['id']}] ({p['title']}): {p['text']}" for p in passages]
        kg_lines = [f"- {f}" for f in verification.inferred_facts[:5]]

        status_msg = (
            "Symbolic constraints SATISFIED."
            if verification.passed
            else f"Symbolic constraints FLAGGED ({len(verification.violations)} issue(s)): "
            + "; ".join(verification.violations)
        )

        answer = (
            f"Target Concept: {goal}\n"
            f"Symbolic Check: {status_msg}\n"
            f"Knowledge Graph Relations:\n" + ("\n".join(kg_lines) if kg_lines else "- None") + "\n"
            f"Retrieved Neural Evidence:\n" + "\n".join(evidence_lines)
        )

        # Simple lexical groundedness proxy: fraction of key terms from answer present in retrieved corpus
        evidence_corpus = " ".join(str(p["text"]).lower() for p in passages)
        key_terms = [w.strip(".,():") for w in query.lower().split() if len(w) > 4]
        matched_terms = sum(1 for t in key_terms if t in evidence_corpus)
        grounded_ratio = round(matched_terms / max(len(key_terms), 1), 3)

        return AgentResponse(
            query=query,
            selected_goal=goal,
            symbolic_verification=verification,
            retrieved_passages=passages,
            answer=answer,
            grounded_ratio=grounded_ratio,
        )