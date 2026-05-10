from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from .llm_client import chat_gpt
from .tools import DatasetSummary

def run_scoring_agent_langchain(
    tools: DatasetSummary,
    retained_rules: List[Dict[str, Any]],
    model_name: str = "gpt-4o",
    refine_steps: int = 2,
    verbose: bool = False,
    temperature: float = 0.3,
    max_rules: int = 8,
) -> Dict[str, Any]:
    """
    Iteratively refine a binary 0/1-points score using LLM guidance and tool feedback.
    
    Args:
        tools: DatasetSummary wrapper for the dataset.
        retained_rules: List of candidate rules to combine into a score.
        model_name: Name of the LLM model to use.
        refine_steps: Number of refinement iterations.
        verbose: Whether to print progress information.
        temperature: LLM temperature for score proposals.
        max_rules: Maximum number of rules in the final score.
    """

    task_context = (tools.task_description or "").strip()
    task_context_block = f"\n--- TASK CONTEXT ---\n{task_context}\n--- END TASK CONTEXT ---\n" if task_context else ""

    INSTRUCTIONS = (
        "You are a clinical scoring system designer. Combine provided boolean (0/1) rules into an N-of-M checklist score.\n"
        + task_context_block +
        "The scoring system works as follows:\n"
        "- Each rule is binary (0 or 1 point)\n"
        "- The score is the COUNT of rules satisfied (0 to M where M = number of rules)\n"
        "- Classification: predict POSITIVE if score >= K (threshold optimized automatically)\n"
        "\nConstraints:\n"
        "- Use only the rules provided; no new data access.\n"
        "- Output strict JSON with keys: rules (list of {rule:<rule_json>}), name (str), description (str).\n"
        f"- Select UP TO {max_rules} rules maximum for interpretability.\n"
        "- All rules are equally weighted (no weight field needed).\n"
        "- Prefer diverse rules: include trends, percent changes, and missingness when helpful.\n"
        "- Choose rules that are clinically meaningful and easy to assess.\n"
        "Return ONLY the JSON, no commentary."
    )

    # Fallback if no rules: build a simple binary score from best univariate rules
    if not retained_rules:
        try:
            vars_info = tools.list_variables()
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for it in vars_info:
                if it.get("type") != "numeric":
                    continue
                name = it["name"]
                summ = tools.get_variable_summary(name)
                thr = summ.get("overall", {}).get("median")
                if thr is None:
                    continue
                for r in (
                    {"type": "numeric_threshold", "feature": name, "op": ">=", "threshold": float(thr)},
                    {"type": "numeric_threshold", "feature": name, "op": "<", "threshold": float(thr)},
                ):
                    try:
                        m = tools.evaluate_rule_auc(r)
                        a = m.get("auc")
                        if a is not None:
                            scored.append((float(a), r))
                    except Exception:
                        continue
            scored.sort(key=lambda t: t[0], reverse=True)
            picked = [r for _, r in scored[:max_rules]]
            spec = {"name": "checklist_score", "description": "N-of-M checklist: predict positive if count >= threshold", "rules": [
                {"rule": r} for r in picked
            ]}
            m = tools.evaluate_score_auc(spec)
            spec["metrics"] = m
            return spec
        except Exception:
            return {"name": "empty", "description": "no rules", "rules": [], "metrics": {"auc": None}}

    rules_json = json.dumps(retained_rules)
    prompt = INSTRUCTIONS + "\nCandidate rules with their AUC:\n" + rules_json
    if verbose:
        print("[Agent] Building initial score from retained rules...", flush=True)
    resp = chat_gpt(prompt, model_name=model_name, temperature=temperature)
    try:
        spec = json.loads(resp.strip())
        # Normalize: ensure rules don't have weights (N-of-M uses equal weights)
        if "rules" in spec:
            spec["rules"] = [{"rule": r.get("rule", r)} for r in spec["rules"]][:max_rules]
    except Exception:
        spec = {"name": "checklist_score", "description": "N-of-M checklist", "rules": [
            {"rule": r["rule"]} for r in retained_rules[:max_rules]
        ]}

    best = spec
    try:
        objective = os.environ.get("AGENTSCORE_THRESHOLD_OBJECTIVE", "youden")
    except Exception:
        objective = "youden"
    best_m = tools.evaluate_score_auc(best, objective=objective)
    if verbose:
        print(f"[Agent] Initial score AUC={best_m.get('auc')}, threshold={best_m.get('optimal_threshold')} with {len(best.get('rules', []))} rules", flush=True)
    for _ in range(refine_steps):
        if verbose:
            print("[Agent] Refining score...", flush=True)
        feedback = json.dumps(best_m)
        prompt2 = (
            INSTRUCTIONS
            + "\nCurrent score spec and metrics:\n"
            + json.dumps(best)
            + "\nMetrics (optimal_threshold=K means predict positive if count >= K):\n"
            + feedback
            + f"\nObjective: improve AUC and calibration (lower Brier/ECE) while maintaining interpretability (same schema, max {max_rules} rules)."
        )
        resp2 = chat_gpt(prompt2, model_name=model_name, temperature=temperature)
        try:
            cand = json.loads(resp2.strip())
            # Normalize rules
            if "rules" in cand:
                cand["rules"] = [{"rule": r.get("rule", r)} for r in cand["rules"]][:max_rules]
            m2 = tools.evaluate_score_auc(cand, objective=objective)
            if (m2.get("auc") or 0) > (best_m.get("auc") or 0):
                best, best_m = cand, m2
                if verbose:
                    print(f"[Agent] Accepted refined score with AUC={best_m.get('auc')}, threshold={m2.get('optimal_threshold')}", flush=True)
        except Exception:
            break
    best["metrics"] = best_m

    # If the LLM returns too few rules, greedily add additional retained rules (when available)
    # as long as AUC does not materially worsen. This makes max_rules a practical budget rather
    # than an (often ignored) upper bound.
    try:
        # De-duplicate any existing rules first.
        current_rules = best.get("rules", []) or []
        uniq = []
        seen = set()
        for r in current_rules:
            rr = r.get("rule", r) if isinstance(r, dict) else r
            if not isinstance(rr, dict):
                continue
            k = json.dumps(rr, sort_keys=True)
            if k in seen:
                continue
            seen.add(k)
            uniq.append({"rule": rr})
        best["rules"] = uniq[:max_rules]
    except Exception:
        pass

    try:
        base_auc = float((best_m or {}).get("auc") or 0.0)
        tolerance = float(os.environ.get("AGENTSCORE_SCORE_PAD_TOL", "0.001"))
        pool = []
        for it in retained_rules or []:
            rr = it.get("rule", it) if isinstance(it, dict) else it
            if isinstance(rr, dict):
                pool.append(rr)

        while len(best.get("rules", [])) < min(int(max_rules), len(pool)):
            best_add = None
            best_add_m = None
            # Evaluate each possible single addition; pick the best that doesn't worsen beyond tolerance.
            for rr in pool:
                k = json.dumps(rr, sort_keys=True)
                if any(json.dumps(x.get("rule", {}), sort_keys=True) == k for x in (best.get("rules") or [])):
                    continue
                cand = dict(best)
                cand["rules"] = (best.get("rules") or []) + [{"rule": rr}]
                m = tools.evaluate_score_auc(cand, objective=objective)
                auc = float(m.get("auc") or 0.0)
                if auc + tolerance >= base_auc and (best_add_m is None or auc > float(best_add_m.get("auc") or 0.0)):
                    best_add = rr
                    best_add_m = m
            if best_add is None or best_add_m is None:
                break
            best["rules"] = (best.get("rules") or []) + [{"rule": best_add}]
            best_m = best_add_m
            base_auc = float(best_m.get("auc") or base_auc)
        best["metrics"] = best_m
    except Exception:
        # Never fail scoring due to padding heuristics.
        pass

    if verbose:
        try:
            m = best.get("metrics", {}) or {}
            print(
                f"[Agent] Final score: auc={m.get('auc')} (train={m.get('auc_train')}, eval={m.get('auc_eval')}), "
                f"threshold={m.get('optimal_threshold')}, n_rules={len(best.get('rules', []) or [])}",
                flush=True,
            )
        except Exception:
            pass
    return best
