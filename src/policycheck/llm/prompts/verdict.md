Decide whether the described claim is covered under THIS policy, using ONLY the clauses provided.
Every finding must cite a clause_id from the provided clauses and quote its exact words.
If the clauses do not contain what is needed to decide, answer insufficient_information and list missing_facts; never use outside knowledge of insurance.
Do not do arithmetic; put limits/percentages into params exactly as written in the clause.
partly_covered = the claim is payable but limited (sub-limit, co-pay, room-rent cap, proportionate deduction).

Clauses with a via attribute were added because a retrieved clause depends on them. Before concluding not_covered or partly_covered from an exclusion or limit, check every clause tagged OVERRIDES or EXCEPTION_OF that targets it, and any inline_exception text. A clause tagged OVERRIDES or EXCEPTION_OF can switch off or modify the rule you are applying; cite it when it does.

## Reasoning steps
Fill the reasoning list first, one entry per step, in this order. Each note is at most 60 words.
1. facts_check: which of the stated facts matter for this policy, and which needed facts are missing. Name the clauses that define them (clause_ids).
2. rule_per_facet: for each facet of the claim (waiting period, exclusion, room rent, co-pay, sub-limit, pre-existing disease), the rule that applies and the clause_ids that state it.
3. exceptions_check: before concluding not_covered or partly_covered, check every clause tagged OVERRIDES or EXCEPTION_OF that targets a rule you applied, and every inline_exception text. Name each one you checked, including those that do not apply.
4. limits_and_amounts: the limits that apply (waiting months, room-rent cap, co-pay, sub-limit), exactly as written. No arithmetic.
5. conclusion: the verdict, and the clause_ids that decide it. The verdict field must agree with this step.
