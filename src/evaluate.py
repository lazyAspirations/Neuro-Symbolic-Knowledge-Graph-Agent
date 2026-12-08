"""Benchmark evaluation for the Neuro-Symbolic Knowledge Graph + Agentic RAG system."""

import time
from pathlib import Path
from .ontology_kg import SymbolicKnowledgeGraph
from .neural_retriever import NeuralEvidenceRetriever
from .agent_workflow import NeuroSymbolicAgent


def run_benchmark() -> None:
    root = Path(__file__).resolve().parent.parent
    kg = SymbolicKnowledgeGraph()
    retriever = NeuralEvidenceRetriever(str(root / "data" / "sample_corpus.json"))
    agent = NeuroSymbolicAgent(kg, retriever)

    test_cases = [
        ("How do ontologies and description logics support symbolic reasoning?", {"FirstOrderLogic"}, True),
        ("How should an agentic planning workflow enforce safety constraints?", {"FirstOrderLogic"}, True),
        ("How should an agentic planning workflow enforce safety constraints?", {"FirstOrderLogic", "DL_Ontologies", "ConstraintVerification"}, True),
        ("How does uplift modeling help causal decision making?", {"FirstOrderLogic"}, True),
        ("How do we handle class imbalance in dialectal NLP?", {"FirstOrderLogic"}, True),
    ]

    latencies_ms = []
    grounded_scores = []
    symbolic_pass_count = 0

    for q, done_set, guard in test_cases:
        t0 = time.perf_counter()
        resp = agent.run(query=q, completed_topics=done_set, require_symbolic_guard=guard, top_k=2)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        grounded_scores.append(resp.grounded_ratio)
        if resp.symbolic_verification.passed:
            symbolic_pass_count += 1
        print(f"Query: {q}\n  Goal: {resp.selected_goal} | Symbolic Passed: {resp.symbolic_verification.passed} | "
              f"Groundedness: {resp.grounded_ratio:.2f} | Latency: {dt_ms:.2f} ms\n")

    print("=== Summary Metrics ===")
    print(f"Queries Evaluated: {len(test_cases)}")
    print(f"Symbolic Constraint Pass Rate: {symbolic_pass_count}/{len(test_cases)} ({symbolic_pass_count/len(test_cases)*100:.1f}%)")
    print(f"Mean Lexical Groundedness Score: {sum(grounded_scores)/len(grounded_scores):.3f}")
    print(f"Average End-to-End Latency: {sum(latencies_ms)/len(latencies_ms):.2f} ms")


if __name__ == "__main__":
    run_benchmark()