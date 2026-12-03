"""P3 baselines, each run through the same verdict prompt and schema as setup d:

- tokenmatch: setup c, with final_k raised per case until its context has as many bge tokens as setup d's context.
- longcontext: no retrieval; the whole wording of the policy, in document order, in one cached block.
- agentic: setup c's primary clauses, plus a manual tool loop (get_clause, search_clauses).
"""
