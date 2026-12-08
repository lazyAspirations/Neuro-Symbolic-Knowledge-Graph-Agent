"""Symbolic Knowledge Graph with ontological relations, prerequisites, and rule verification."""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import networkx as nx


@dataclass
class VerificationResult:
    passed: bool
    violations: List[str]
    inferred_facts: List[str]
    matched_nodes: List[str]


class SymbolicKnowledgeGraph:
    """In-memory property/ontology graph with symbolic prerequisite & constraint rules."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self._build_default_ontology()

    def _build_default_ontology(self) -> None:
        # Concepts / Entities: (node_id, node_type, attributes)
        entities = [
            ("DL_Ontologies", "Concept", {"domain": "SymbolicAI", "level": "Intermediate"}),
            ("FirstOrderLogic", "Concept", {"domain": "SymbolicAI", "level": "Foundational"}),
            ("AgenticPlanning", "Concept", {"domain": "AgenticAI", "level": "Advanced"}),
            ("ConstraintVerification", "RuleMechanism", {"domain": "NeuroSymbolic", "level": "Intermediate"}),
            ("UpliftModeling", "Method", {"domain": "CausalAI", "level": "Intermediate"}),
            ("DialectNLP", "Application", {"domain": "NLP", "level": "Intermediate"}),
            ("ClassImbalanceMitigation", "Technique", {"domain": "ML", "level": "Foundational"}),
            ("ProductionDeployment", "Constraint", {"domain": "Systems", "level": "Strict"}),
        ]
        for nid, ntype, attrs in entities:
            self.graph.add_node(nid, node_type=ntype, **attrs)

        # Typed relations: (source, target, relation_type)
        relations = [
            ("FirstOrderLogic", "DL_Ontologies", "PREREQUISITE_FOR"),
            ("DL_Ontologies", "ConstraintVerification", "ENABLES"),
            ("ConstraintVerification", "AgenticPlanning", "CONSTRAINS"),
            ("ClassImbalanceMitigation", "DialectNLP", "IMPROVES"),
            ("UpliftModeling", "AgenticPlanning", "INFORMS_DECISION"),
            ("ProductionDeployment", "ConstraintVerification", "REQUIRES"),
        ]
        for src, dst, rel in relations:
            self.graph.add_edge(src, dst, relation=rel)

    def get_prerequisites(self, target_node: str) -> List[str]:
        prereqs: List[str] = []
        for u, v, data in self.graph.in_edges(target_node, data=True):
            if data.get("relation") == "PREREQUISITE_FOR":
                prereqs.append(u)
                prereqs.extend(self.get_prerequisites(u))
        return list(dict.fromkeys(prereqs))

    def infer_transitive_dependencies(self, node: str) -> List[str]:
        visited: Set[str] = set()
        stack = [node]
        inferred: List[str] = []
        while stack:
            curr = stack.pop()
            for _, nxt, data in self.graph.out_edges(curr, data=True):
                rel = data.get("relation", "RELATED")
                fact = f"({curr}) -[{rel}]-> ({nxt})"
                if fact not in inferred:
                    inferred.append(fact)
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return inferred

    def verify_plan(
        self,
        goal_node: str,
        completed_topics: Set[str],
        require_symbolic_guard: bool = True,
    ) -> VerificationResult:
        """Verify whether a proposed AI/study/system plan satisfies symbolic rules."""
        violations: List[str] = []
        matched_nodes: List[str] = []

        if goal_node not in self.graph:
            return VerificationResult(
                passed=False,
                violations=[f"Unknown ontology concept '{goal_node}'."],
                inferred_facts=[],
                matched_nodes=[],
            )

        matched_nodes.append(goal_node)
        prereqs = self.get_prerequisites(goal_node)
        for p in prereqs:
            matched_nodes.append(p)
            if p not in completed_topics:
                violations.append(f"Missing prerequisite '{p}' required before '{goal_node}'.")

        # Hard neuro-symbolic rule: AgenticPlanning in high-stakes/production settings
        # requires ConstraintVerification unless explicitly bypassed.
        if goal_node == "AgenticPlanning" and require_symbolic_guard:
            if "ConstraintVerification" not in completed_topics:
                violations.append(
                    "Symbolic policy violation: 'AgenticPlanning' requires 'ConstraintVerification' guard."
                )

        inferred = self.infer_transitive_dependencies(goal_node)
        return VerificationResult(
            passed=len(violations) == 0,
            violations=violations,
            inferred_facts=inferred,
            matched_nodes=list(dict.fromkeys(matched_nodes)),
        )

    def query_by_keyword(self, query: str) -> Tuple[List[str], List[str]]:
        q_lower = query.lower()
        hits = [n for n in self.graph.nodes if any(tok in n.lower() for tok in q_lower.split())]
        if not hits:
            # Fallback keyword mapping
            mapping = {
                "ontology": "DL_Ontologies",
                "logic": "FirstOrderLogic",
                "agent": "AgenticPlanning",
                "constraint": "ConstraintVerification",
                "causal": "UpliftModeling",
                "uplift": "UpliftModeling",
                "dialect": "DialectNLP",
                "darija": "DialectNLP",
                "imbalance": "ClassImbalanceMitigation",
            }
            for kw, node in mapping.items():
                if kw in q_lower:
                    hits.append(node)
        facts: List[str] = []
        for h in dict.fromkeys(hits):
            facts.extend(self.infer_transitive_dependencies(h))
        return list(dict.fromkeys(hits)), list(dict.fromkeys(facts))