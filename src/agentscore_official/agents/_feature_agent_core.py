from __future__ import annotations

import itertools
import json
import math
import os
import re
import warnings
from typing import Any, Dict, List, Set, Tuple, Union

import numpy as np
import pandas as pd

from ._langchain_helpers import *
from .llm_client import chat_gpt
from .tools import DatasetSummary

try:
    from langchain_core._api.deprecation import LangChainPendingDeprecationWarning
    warnings.filterwarnings(
        "ignore",
        category=LangChainPendingDeprecationWarning,
        module=r"langgraph\.cache\.base",
    )
except Exception:
    pass

try:
    from langgraph.graph import END, StateGraph
except Exception:
    StateGraph = None
    END = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

def run_feature_agent_langchain(
    tools: DatasetSummary,
    model_name: str = "gpt-4o",
    max_rules: int = 6,
    iterations: int = 4,
    auc_threshold: Union[float, str] = "auto",
    verbose: bool = False,
    temperature: float = 0.3,
    validate_plausibility: bool = True,
    discover_interactions: bool = True,
    enforce_diversity: bool = True,
    score_diversification: bool = True,
    diversify_jaccard_threshold: float = 0.85,
    diversify_min_pos_gain: float = 0.01,
    proposal_tracking: bool = True,
) -> List[Dict[str, Any]]:
    """
    Iteratively propose and evaluate binary clinical rules using a LangGraph state machine.
    Falls back to a simple Python loop if langgraph is unavailable.
    
    Args:
        tools: DatasetSummary wrapper for the dataset.
        model_name: Name of the LLM model to use.
        max_rules: Maximum number of rules to retain.
        iterations: Number of refinement iterations.
        auc_threshold: Minimum AUC to retain a rule. Can be:
            - float: Fixed threshold (e.g., 0.6)
            - "auto": Adaptive threshold based on univariate feature AUCs
            - "auto:X.XX": Adaptive with custom base threshold (e.g., "auto:0.55")
        verbose: Whether to print progress information.
        temperature: LLM temperature for rule proposals (lower = more deterministic).
        validate_plausibility: Whether to use LLM to validate clinical plausibility of rules.
        discover_interactions: Whether to search for synergistic 2-way feature interactions.
        enforce_diversity: Whether to enforce diverse rule types in the feature agent.
        score_diversification: Whether to avoid redundant rules by positive-coverage overlap.
        diversify_jaccard_threshold: Reject candidates too similar (Jaccard on positives) to existing rules.
        diversify_min_pos_gain: Allow redundant candidates only if they add enough new positive coverage.
        proposal_tracking: Whether to show the LLM how often each column was targeted.
    """

    detailed_logs = os.environ.get("AGENTSCORE_DETAILED_LOGS", "0").lower() in {"1", "true", "yes", "on"}

    # ---- Resolve adaptive threshold ----
    if isinstance(auc_threshold, str):
        if auc_threshold == "auto":
            resolved_threshold = compute_adaptive_threshold(
                tools, strategy="univariate_relative", base_threshold=0.55, margin=0.05
            )
        elif auc_threshold.startswith("auto:"):
            try:
                base = float(auc_threshold.split(":")[1])
            except (IndexError, ValueError):
                base = 0.55
            resolved_threshold = compute_adaptive_threshold(
                tools, strategy="univariate_relative", base_threshold=base, margin=0.05
            )
        else:
            # Try to parse as float
            try:
                resolved_threshold = float(auc_threshold)
            except ValueError:
                resolved_threshold = 0.6
    else:
        resolved_threshold = float(auc_threshold)
    
    if verbose and detailed_logs:
        print(f"[Agent] Using AUC threshold: {resolved_threshold:.3f}", flush=True)

    def _dedupe_and_sort_by_auc(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        uniq: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for it in items:
            rr = it.get("rule") if isinstance(it, dict) else None
            if not isinstance(rr, dict):
                continue
            try:
                k = json.dumps(rr, sort_keys=True)
            except Exception:
                continue
            if k in seen:
                continue
            seen.add(k)
            try:
                auc_v = float(it.get("auc")) if it.get("auc") is not None else 0.0
            except Exception:
                auc_v = 0.0
            uniq.append({"rule": rr, "auc": auc_v})
        uniq.sort(key=lambda x: float(x.get("auc") or 0.0), reverse=True)
        return uniq


    def _pad_to_max_rules(retained_rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensure we return up to `max_rules` rules, preferring highest AUC."""
        retained_rules = _dedupe_and_sort_by_auc(retained_rules or [])
        if len(retained_rules) >= max_rules:
            return retained_rules[:max_rules]

        # Try deterministic numeric thresholds for top univariate numeric features.
        pool = list(retained_rules)
        try:
            ranked = tools.get_feature_importance_univariate(top_k=max(80, 12 * int(max_rules)))
            feats = [r.get("feature") for r in ranked if isinstance(r, dict) and isinstance(r.get("feature"), str)]
        except Exception:
            feats = []
        for feat in feats:
            if len(pool) >= max_rules:
                break
            try:
                best = tools.get_optimal_threshold(str(feat), n_candidates=12)
            except Exception:
                continue
            if not isinstance(best, dict) or best.get("error"):
                continue
            op = best.get("best_op")
            thr = best.get("best_threshold")
            auc = best.get("auc")
            if op not in {">=", "<", ">", "<="} or thr is None or auc is None:
                continue
            rule = {"type": "numeric_threshold", "feature": str(feat), "op": op, "threshold": float(thr)}
            try:
                rule = _simplify_rule_threshold(rule)
            except Exception:
                pass
            try:
                auc_f = float(auc)
            except Exception:
                auc_f = 0.0
            pool.append({"rule": rule, "auc": auc_f})

        # If still short, allow below-threshold backfill (existing helper).
        pool = _backfill_threshold_rules(_dedupe_and_sort_by_auc(pool), allow_below_threshold=True)
        pool = _dedupe_and_sort_by_auc(pool)

        # Prefer rules >= threshold; if not enough, take best remaining to fill.
        above = [r for r in pool if float(r.get("auc") or 0.0) >= float(resolved_threshold)]
        if len(above) >= max_rules:
            return above[:max_rules]
        needed = int(max_rules - len(above))
        below = [r for r in pool if r not in above]
        return (above + below[:needed])[:max_rules]

    def _log(kind: str, **fields: Any) -> None:
        try:
            tools.log_event(kind, **fields)  # type: ignore[attr-defined]
        except Exception:
            pass

    try:
        _log("semantic_profile", **(tools.semantic_profile() or {}))  # type: ignore[attr-defined]
    except Exception:
        pass

    task_context = (tools.task_description or "").strip()
    task_context_block = f"\n--- TASK CONTEXT ---\n{task_context}\n--- END TASK CONTEXT ---\n" if task_context else ""

    def _backfill_threshold_rules(
        retained_rules: List[Dict[str, Any]],
        *,
        allow_below_threshold: bool,
    ) -> List[Dict[str, Any]]:
        if len(retained_rules) >= max_rules:
            return retained_rules
        used = set()
        for it in retained_rules:
            rule = (it or {}).get("rule") if isinstance(it, dict) else None
            if isinstance(rule, dict) and isinstance(rule.get("feature"), str):
                used.add(rule["feature"])
        try:
            ranked = tools.get_feature_importance_univariate(top_k=max(40, 8 * int(max_rules)))
            feats = [r.get("feature") for r in ranked if isinstance(r, dict) and isinstance(r.get("feature"), str)]
        except Exception:
            feats = []
        if not feats:
            try:
                feats = [v["name"] for v in tools.list_variables() if v.get("type") == "numeric"]
            except Exception:
                feats = []

        skipped_count = 0
        for feat in feats:
            if len(retained_rules) >= max_rules:
                break
            if feat in used:
                skipped_count += 1
                continue
            try:
                best = tools.get_optimal_threshold(feat, n_candidates=12)
            except Exception as e:
                _log("proposal_reject", reason="eval_exception", source="backfill", feature=feat, error=type(e).__name__)
                continue
            if not isinstance(best, dict) or best.get("error"):
                _log("proposal_reject", reason="eval_exception", source="backfill", feature=feat)
                continue
            op = best.get("best_op")
            thr = best.get("best_threshold")
            auc = best.get("auc")
            if op not in {">=", "<", ">", "<="} or thr is None or auc is None:
                continue
            auc_f = float(auc)
            if (not allow_below_threshold) and auc_f < float(resolved_threshold):
                _log("proposal_reject", reason="below_threshold", source="backfill", feature=feat, auc=float(auc_f), threshold=float(resolved_threshold))
                continue
            rule = {"type": "numeric_threshold", "feature": feat, "op": op, "threshold": float(thr)}
            rule = _simplify_rule_threshold(rule)
            retained_rules.append({"rule": rule, "auc": auc_f})
            used.add(feat)
            _log("proposal_accept", source="backfill", rule_type=rule.get("type"), feature=feat, auc=float(auc_f))

        return retained_rules

    def _format_vars() -> str:
        items = tools.list_variables()
        lines = [f"- {it['name']} ({it['type']})" for it in items]
        return "\n".join(lines)

    var_list = _format_vars()
    
    # Get analysis insights to guide the agent
    def _get_analysis_context() -> str:
        """Build context from analysis tools to help agent make informed decisions."""
        context_parts = []
        
        # Top predictive features
        try:
            top_features = tools.get_feature_importance_univariate(top_k=10)
            if top_features:
                feat_lines = [f"  - {f['feature']}: AUC={f['auc']}, direction={f['direction']}" for f in top_features[:5]]
                context_parts.append("Top predictive features:\n" + "\n".join(feat_lines))
        except Exception:
            pass
        
        # Informative missingness patterns
        try:
            missing_patterns = tools.get_missing_pattern_analysis(top_k=5)
            if missing_patterns:
                miss_lines = [f"  - {m['feature']}: missing_frac={m['missing_frac']}, {m['direction']}" for m in missing_patterns[:3]]
                context_parts.append("Features with informative missingness:\n" + "\n".join(miss_lines))
        except Exception:
            pass
        
        # Suggested derived features
        try:
            derived = tools.suggest_derived_features(top_k=3)
            if derived:
                der_lines = [f"  - {d['expression']}: AUC={d['auc']}" for d in derived]
                context_parts.append("Potentially useful derived features:\n" + "\n".join(der_lines))
        except Exception:
            pass
        
        # Feature correlation groups (NEW: helps avoid redundant selections)
        try:
            corr_groups = tools.get_correlated_feature_groups(threshold=0.7, top_k_features=20)
            if corr_groups.get("groups"):
                group_lines = []
                for i, group in enumerate(corr_groups["groups"][:5], 1):
                    group_lines.append(f"  Group {i}: {', '.join(group[:4])}{'...' if len(group) > 4 else ''}")
                context_parts.append(
                    "Highly correlated feature groups (avoid selecting multiple from same group):\n" 
                    + "\n".join(group_lines)
                )
        except Exception:
            pass
        
        return "\n\n".join(context_parts) if context_parts else ""

    analysis_context = _get_analysis_context()
    # Add compact "tool outputs" to guide the LLM toward strong, valid rules.
    try:
        shortlist = tools.baseline_feature_shortlist(top_k=10)
    except Exception:
        shortlist = {}
    try:
        best_templates = tools.best_rule_templates(top_k_features=8)
    except Exception:
        best_templates = []
    try:
        derived_templates = tools.derived_rule_templates(top_k=5)
    except Exception:
        derived_templates = []
    try:
        interaction_templates = tools.interaction_rule_templates(top_k_features=10, max_pairs=15, min_lift=0.0)
    except Exception:
        interaction_templates = []
    # FasterRisk suggested features with directions (agent finds round thresholds)
    try:
        fasterrisk_features = tools.fasterrisk_suggested_features(max_rules=max_rules)
    except Exception:
        fasterrisk_features = {}

    INSTRUCTIONS = (
        "You are a feature selection agent for clinical risk modeling.\n"
        + task_context_block +
        "Propose binary (0/1) clinical features as JSON lines. Allowed rule types and schemas:\n"
        "- numeric_threshold: {\"type\":\"numeric_threshold\", \"feature\": str, \"op\": one of ['>=','>','<=','<'], \"threshold\": number}\n"
        "- numeric_range: {\"type\":\"numeric_range\", \"feature\": str, \"low\": number, \"high\": number}  # e.g., normal Temp 36-38\n"
        "- categorical_in: {\"type\":\"categorical_in\", \"feature\": str, \"in\": [category,...]}\n"
        "- binary_true: {\"type\":\"binary_true\", \"feature\": str}  # true if value is 1/yes/true/positive or numeric>0\n"
        "- derived_numeric_threshold: {\"type\":\"derived_numeric_threshold\", \"expr\": str, \"op\": ['>=','>','<=','<'], \"threshold\": number}\n"
        "    Example: {\"type\":\"derived_numeric_threshold\", \"expr\": \"BUN__last / Creatinine__last\", \"op\": \">=\", \"threshold\": 20}  # BUN/Cr ratio\n"
        "    Example: {\"type\":\"derived_numeric_threshold\", \"expr\": \"HR__last - HR__first\", \"op\": \">=\", \"threshold\": 10}  # HR increase\n"
        "    Example: {\"type\":\"derived_numeric_threshold\", \"expr\": \"(SBP__last - DBP__last)\", \"op\": \"<=\", \"threshold\": 30}  # narrow pulse pressure\n"
        "- count_present: {\"type\":\"count_present\", \"features\": [str,...], \"min_count\": int}  # at least N of these features are abnormal\n"
        "- logical: {\"type\":\"logical\", \"op\": \"and\"|\"or\", \"rules\": [<rule>, ...]}  # combine sub-rules with AND/OR\n"
        "    Example: {\"type\":\"logical\", \"op\": \"and\", \"rules\": [{\"type\":\"numeric_threshold\", \"feature\":\"HR__last\", \"op\":\">=\", \"threshold\":100}, {\"type\":\"numeric_threshold\", \"feature\":\"SBP__last\", \"op\":\"<\", \"threshold\":90}]}\n"
        "- percent_change: {\"type\":\"percent_change\", \"feature_t0\": str, \"feature_t1\": str, \"pct\": number, \"op\": ['>=','>','<=','<'], \"direction\": 'increase'|'decrease'}\n"
        "- zscore_threshold: {\"type\":\"zscore_threshold\", \"feature\": str, \"op\": ['>=','>','<=','<'], \"z\": number}  # z>2 means >2 std above mean\n"
        "- quantile_threshold: {\"type\":\"quantile_threshold\", \"feature\": str, \"op\": ['>=','>','<=','<'], \"q\": float in [0,1]}  # q=0.75 means above 75th percentile\n"
        "\n"
        "RULE DIVERSITY GUIDELINES:\n"
        "- Include a MIX of rule types for interpretability:\n"
        "  * Simple thresholds (numeric_threshold) are good - use 4-6 of these\n"
        "  * Consider 1-2 derived rules (ratios, differences) if clinically meaningful\n"
        "  * Consider 1 logical rule (AND/OR) only if the combination is medically sensible\n"
        "  * Consider missing_indicator if missingness has clinical meaning\n"
        "- Use BOTH high and low thresholds: '<' for low values, '>=' for high values\n"
        "\n"
        "CLINICAL INTERPRETABILITY:\n"
        "- PREFER features with __last, __first, __min, __max suffixes over __std, __slope\n"
        "- Use ROUND thresholds: HR >= 90 (not 87.3), Temp >= 38.5 (not 38.127), Lactate >= 2\n"
        "- For derived expressions, use clinically meaningful ratios (BUN/Cr, Shock Index=HR/SBP)\n"
        "- Prefer quantile_threshold (q=0.75 or q=0.25) when exact cutoffs are unclear\n"
        "\n"
        "Constraints:\n"
        "- Output ONLY strict JSON, one rule per line.\n"
        "- Use only provided variable names; check suffixes like __last, __first, __min, __max.\n"
        f"- Minimum acceptable rule AUC when evaluated: {float(resolved_threshold):.3f}.\n"
    )
    
    # Add analysis context if available
    if analysis_context:
        INSTRUCTIONS += f"\n--- DATA ANALYSIS INSIGHTS ---\n{analysis_context}\n--- END INSIGHTS ---\n"
    if shortlist or best_templates or derived_templates or interaction_templates:
        INSTRUCTIONS += "\n--- TOOL GUIDANCE (use these names/rules) ---\n"
        if isinstance(shortlist, dict) and shortlist:
            INSTRUCTIONS += "Baseline feature shortlist (use exact names):\n"
            INSTRUCTIONS += json.dumps(shortlist) + "\n"
        if best_templates:
            INSTRUCTIONS += "High-signal rule templates (copy/adapt):\n"
            INSTRUCTIONS += json.dumps(best_templates[:8]) + "\n"
        if derived_templates:
            INSTRUCTIONS += "Derived-rule templates:\n"
            INSTRUCTIONS += json.dumps(derived_templates[:5]) + "\n"
        if interaction_templates:
            INSTRUCTIONS += "Interaction-rule templates:\n"
            INSTRUCTIONS += json.dumps(interaction_templates[:5]) + "\n"
        if isinstance(fasterrisk_features, dict) and fasterrisk_features.get("available"):
            INSTRUCTIONS += "\n--- FASTERRISK PRIORITY FEATURES (start with these!) ---\n"
            INSTRUCTIONS += "These features are mathematically identified as most predictive.\n"
            INSTRUCTIONS += "Use them as your FIRST rules, but find ROUND NUMBER thresholds.\n\n"
            fr_feats = fasterrisk_features.get("features", [])
            for ff in fr_feats[:max_rules]:
                feat = ff["feature"]
                direction = ff["direction"]
                stats = ff.get("stats", {})
                hint = ff.get("search_hint", "")
                INSTRUCTIONS += f"  - {feat}: {direction}\n"
                INSTRUCTIONS += f"    Stats: p25={stats.get('p25')}, median={stats.get('median')}, p75={stats.get('p75')}\n"
                INSTRUCTIONS += f"    {hint}\n"
            INSTRUCTIONS += "\nCreate rules for these features using round thresholds (e.g., age > 65, HR > 100).\n"
            INSTRUCTIONS += "--- END FASTERRISK ---\n"
        INSTRUCTIONS += "--- END TOOL GUIDANCE ---\n"

    # Fallback simple loop if langgraph isn't available
    if StateGraph is None:
        retained: List[Dict[str, Any]] = []
        tried: List[str] = []
        retained_masks_pos: List[np.ndarray] = []
        retained_union_pos: np.ndarray | None = None
        columns_set = set(map(str, tools.X.columns))
        proposals_by_col: Dict[str, int] = {}
        accepted_by_col: Dict[str, int] = {}
        # Track rejected rules with reasons to avoid duplicate proposals
        rejected_rules: List[Dict[str, Any]] = []  # [{rule_summary, reason, auc?}]

        def _pos_mask_eval() -> np.ndarray:
            y = tools.y_eval if tools.y_eval is not None else tools.y
            y01 = pd.to_numeric(y, errors="coerce").fillna(0).astype(int).values
            return (y01 == 1)

        def _mask_pos(rule: Dict[str, Any]) -> np.ndarray:
            mask = tools.rule_mask(rule, use_eval=True)
            pos = _pos_mask_eval()
            if mask.size != pos.size:
                mask = tools.rule_mask(rule, use_eval=False)
                y01 = pd.to_numeric(tools.y, errors="coerce").fillna(0).astype(int).values
                pos = (y01 == 1)
            return (mask.astype(bool) & pos.astype(bool))

        def _should_reject_for_score_diversification(rule: Dict[str, Any], relaxed: bool = False) -> tuple[bool, str]:
            """Check if rule should be rejected for diversification.
            
            Args:
                rule: The rule to check
                relaxed: If True, use relaxed thresholds (for Phase 1 candidate collection)
            """
            if not score_diversification or not retained_masks_pos:
                return False, ""
            cand_pos = _mask_pos(rule)
            if cand_pos.size == 0:
                return False, ""
            nonlocal retained_union_pos
            if retained_union_pos is None:
                u = np.zeros_like(cand_pos, dtype=bool)
                for m in retained_masks_pos:
                    u = np.logical_or(u, m.astype(bool))
                retained_union_pos = u
            max_j = max(_jaccard_similarity(cand_pos, m.astype(bool)) for m in retained_masks_pos)
            pos_total = int(_pos_mask_eval().sum())
            gain = float(np.logical_and(cand_pos, np.logical_not(retained_union_pos)).sum() / max(pos_total, 1))
            
            # Use relaxed thresholds for Phase 1 candidate collection
            if relaxed:
                jac_thr = min(0.95, float(diversify_jaccard_threshold) + 0.10)
                gain_thr = max(0.001, float(diversify_min_pos_gain) * 0.5)
            else:
                jac_thr = float(diversify_jaccard_threshold)
                gain_thr = float(diversify_min_pos_gain)
            
            if max_j >= jac_thr and gain < gain_thr:
                return True, f"max_jaccard={max_j:.2f}, new_pos_gain={gain:.3f}"
            return False, ""

        def _proposal_tracking_report() -> str:
            if not proposal_tracking:
                return ""
            # Only show columns the agent can actually reference (tools.X columns).
            total_props = int(sum(proposals_by_col.values()))
            if total_props <= 0:
                # Before any proposals, just instruct to explore broadly.
                return (
                    "\nPROPOSAL TARGETING:\n"
                    "- Try to consider many different columns (avoid repeatedly reusing the same measurement).\n"
                )
            # Top targeted
            top = sorted(proposals_by_col.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            top_s = ", ".join([f"{k}({v})" for k, v in top]) if top else "none"
            # Show a few never-targeted examples (deterministic)
            zeros = [c for c in sorted(columns_set) if proposals_by_col.get(c, 0) == 0]
            zero_s = ", ".join(zeros[:8]) if zeros else "none"
            
            # Add rejection summary to help LLM avoid repeating failed proposals
            rejection_summary = ""
            if rejected_rules:
                # Group rejections by reason
                by_reason: Dict[str, List[str]] = {}
                for rej in rejected_rules[-20:]:  # Last 20 rejections
                    reason = rej.get("reason", "unknown")
                    summary = rej.get("summary", "?")
                    by_reason.setdefault(reason, []).append(summary)
                rejection_lines = []
                for reason, summaries in sorted(by_reason.items()):
                    examples = ", ".join(summaries[:3])
                    if len(summaries) > 3:
                        examples += f" (+{len(summaries)-3} more)"
                    rejection_lines.append(f"  - {reason}: {examples}")
                if rejection_lines:
                    rejection_summary = "\nRECENT REJECTIONS (avoid similar proposals):\n" + "\n".join(rejection_lines) + "\n"
            
            return (
                "\nPROPOSAL TARGETING (per column):\n"
                f"- Total parsed proposals so far: {total_props}\n"
                f"- Most targeted columns: {top_s}\n"
                f"- Never targeted yet (examples): {zero_s}\n"
                "- Prefer proposing rules using under-targeted columns, unless you have a strong reason.\n"
                + rejection_summary
            )
        
        def _summarize_rule(rule: Dict[str, Any]) -> str:
            """Create a short human-readable summary of a rule for rejection tracking."""
            rtype = rule.get("type", "?")
            if rtype == "numeric_threshold":
                return f"{rule.get('feature')} {rule.get('op')} {rule.get('threshold')}"
            elif rtype == "logical":
                op = rule.get("op", "and")
                sub_rules = rule.get("rules", [])
                subs = [_summarize_rule(r) for r in sub_rules[:2]]
                return f"({' {0} '.format(op.upper()).join(subs)})"
            elif rtype == "derived_numeric_threshold":
                return f"({rule.get('expr')}) {rule.get('op')} {rule.get('threshold')}"
            else:
                feat = rule.get("feature", rule.get("features", "?"))
                return f"{rtype}:{feat}"
        
        def _track_rejection(rule: Dict[str, Any], reason: str, auc: float | None = None) -> None:
            """Track a rejected rule to avoid duplicate proposals."""
            if len(rejected_rules) < 50:  # Limit memory usage
                rejected_rules.append({
                    "summary": _summarize_rule(rule),
                    "reason": reason,
                    "auc": auc,
                })
        
        # =============================================================
        # PHASE 1: Build CANDIDATE POOL of threshold-based rules
        # Collect MORE than max_rules (2x) so Phase 2 can select the best subset
        # PRIORITY: Use FasterRisk features first with optimal thresholds
        # NOTE: Use relaxed diversification in Phase 1 (higher thresholds) since
        #       Phase 2 will do greedy selection based on combined AUC anyway
        # =============================================================
        candidate_pool_size = max_rules * 2  # Collect 2x candidates for later selection
        # Relax diversification thresholds for Phase 1 candidate collection
        phase1_jaccard_threshold = min(0.95, float(diversify_jaccard_threshold) + 0.10)
        phase1_min_pos_gain = max(0.001, float(diversify_min_pos_gain) * 0.5)
        
        if verbose and detailed_logs:
            print(f"[Agent] Phase 1: Building candidate pool of up to {candidate_pool_size} rules (will select best {max_rules})...", flush=True)
        _log("phase_start", phase="fallback_threshold_seed", max_rules=int(max_rules), candidate_pool_size=int(candidate_pool_size))
        
        # STEP 1a: First, try to use FasterRisk suggested features with optimal thresholds
        used_features: Set[str] = set()
        if isinstance(fasterrisk_features, dict) and fasterrisk_features.get("available"):
            fr_feats = fasterrisk_features.get("features", [])
            if verbose and detailed_logs:
                print(f"[Agent] Phase 1a: Processing {len(fr_feats)} FasterRisk features first...", flush=True)
            
            for ff in fr_feats[:candidate_pool_size]:
                if len(retained) >= candidate_pool_size:
                    break
                feat = ff.get("feature")
                if not feat or feat in used_features:
                    continue
                direction = ff.get("direction", "higher_is_riskier")
                
                # Use get_optimal_threshold to find the best threshold with rounding
                try:
                    opt_result = tools.get_optimal_threshold(feat, n_candidates=12, test_round_thresholds=True)
                    if opt_result.get("error"):
                        if verbose and detailed_logs:
                            print(f"[Agent] Phase 1a: Skipping {feat}: {opt_result.get('error')}", flush=True)
                        continue
                    
                    best_thr = opt_result.get("best_threshold")
                    best_op = opt_result.get("best_op")
                    auc_val = opt_result.get("auc", 0.0)
                    
                    # Ensure operator matches FasterRisk direction hint
                    # higher_is_riskier -> use ">=" for high values
                    # lower_is_riskier -> use "<" for low values
                    if direction == "higher_is_riskier" and best_op == "<":
                        # Flip: try the opposite operator at the threshold
                        alt_rule = {"type": "numeric_threshold", "feature": feat, "op": ">=", "threshold": best_thr}
                        try:
                            alt_m = tools.evaluate_rule_auc(alt_rule)
                            if alt_m.get("auc") and float(alt_m["auc"]) >= auc_val * 0.95:
                                best_op = ">="
                                auc_val = float(alt_m["auc"])
                        except Exception:
                            pass
                    elif direction == "lower_is_riskier" and best_op == ">=":
                        alt_rule = {"type": "numeric_threshold", "feature": feat, "op": "<", "threshold": best_thr}
                        try:
                            alt_m = tools.evaluate_rule_auc(alt_rule)
                            if alt_m.get("auc") and float(alt_m["auc"]) >= auc_val * 0.95:
                                best_op = "<"
                                auc_val = float(alt_m["auc"])
                        except Exception:
                            pass
                    
                    if auc_val < 0.52:
                        if verbose and detailed_logs:
                            print(f"[Agent] Phase 1a: Skipping {feat}: AUC {auc_val:.3f} too low", flush=True)
                        continue
                    
                    rule = {"type": "numeric_threshold", "feature": feat, "op": best_op, "threshold": float(best_thr)}
                    simplified_rule = _simplify_rule_threshold(rule)
                    
                    # Check diversification (use relaxed thresholds for Phase 1 candidate collection)
                    if score_diversification:
                        reject, reason = _should_reject_for_score_diversification(simplified_rule, relaxed=True)
                        if reject:
                            if verbose and detailed_logs:
                                print(f"[Agent] Phase 1a: {feat} rejected for diversification: {reason}", flush=True)
                            continue
                    
                    used_features.add(feat)
                    retained.append({"rule": simplified_rule, "auc": auc_val})
                    _log("proposal_accept", source="fasterrisk_seed", rule_type=simplified_rule.get("type"), feature=feat, auc=float(auc_val))
                    if score_diversification:
                        retained_masks_pos.append(_mask_pos(simplified_rule))
                        retained_union_pos = None
                    if verbose and detailed_logs:
                        print(f"[Agent] Phase 1a: Added FasterRisk feature {feat} {best_op} {best_thr} with AUC={auc_val:.3f}. Have {len(retained)}/{candidate_pool_size} candidates", flush=True)
                        
                except Exception as e:
                    if verbose and detailed_logs:
                        print(f"[Agent] Phase 1a: Error processing {feat}: {e}", flush=True)
                    continue
            
            if verbose and detailed_logs:
                print(f"[Agent] Phase 1a complete: {len(retained)} rules from FasterRisk", flush=True)
        
        # STEP 1b: ALWAYS scan all features to find potentially better rules
        # This may replace weaker FasterRisk rules or fill remaining slots
        if verbose and detailed_logs:
            print(f"[Agent] Phase 1b: Scanning all features for better/additional rules...", flush=True)
        
        vars_info = tools.list_variables()
        all_threshold_rules: List[Tuple[float, Dict[str, Any]]] = []
        
        for it in vars_info:
            if it.get("type") != "numeric":
                continue
            name = it["name"]
            if name in used_features:
                continue  # Skip features already used from FasterRisk
                
            # Use optimal threshold search instead of just percentiles
            try:
                opt_result = tools.get_optimal_threshold(name, n_candidates=10, test_round_thresholds=True)
                if opt_result.get("error"):
                    continue
                best_thr = opt_result.get("best_threshold")
                best_op = opt_result.get("best_op")
                auc_val = opt_result.get("auc", 0.0)
                if auc_val >= 0.52 and best_thr is not None:
                    r = {"type": "numeric_threshold", "feature": name, "op": best_op, "threshold": float(best_thr)}
                    all_threshold_rules.append((float(auc_val), r))
            except Exception:
                pass
        
        # Sort by AUC descending
        all_threshold_rules.sort(key=lambda t: t[0], reverse=True)
        
        # Fill candidate pool (up to 2x max_rules)
        for auc_val, rule in all_threshold_rules:
            if len(retained) >= candidate_pool_size:
                break
            feat = rule.get("feature")
            if feat in used_features:
                continue
            if score_diversification:
                reject, reason = _should_reject_for_score_diversification(rule, relaxed=True)
                if reject:
                    if verbose and detailed_logs:
                        print(f"[Agent] Phase 1b: Rejected {feat} for diversification: {reason}", flush=True)
                    _log("proposal_reject", reason="overlap", source="fallback_seed", rule_type=rule.get("type"), feature=feat, note=reason)
                    continue
            used_features.add(feat)
            simplified_rule = _simplify_rule_threshold(rule)
            retained.append({"rule": simplified_rule, "auc": auc_val})
            _log("proposal_accept", source="fallback_seed", rule_type=simplified_rule.get("type"), feature=feat, auc=float(auc_val))
            if score_diversification:
                retained_masks_pos.append(_mask_pos(simplified_rule))
                retained_union_pos = None
            if verbose and detailed_logs:
                print(f"[Agent] Phase 1b: Added {feat} {rule.get('op')} {rule.get('threshold')} with AUC={auc_val:.3f}. Have {len(retained)}/{candidate_pool_size} candidates", flush=True)
        
        if verbose and detailed_logs:
            print(f"[Agent] Phase 1 complete: {len(retained)} candidate rules in pool", flush=True)
        
        # =============================================================
        # PHASE 2: Select best subset from candidate pool
        #          Greedy forward selection maximizing combined AUC
        # =============================================================
        if verbose and detailed_logs:
            print(f"[Agent] Phase 2: Selecting best {max_rules} from {len(retained)} candidates...", flush=True)
        _log("phase_start", phase="phase2_selection", candidates=int(len(retained)), target=int(max_rules))
        
        # If we have more candidates than needed, do greedy selection
        if len(retained) > max_rules:
            candidate_pool = retained.copy()
            selected: List[Dict[str, Any]] = []
            selected_masks_pos: List[Any] = []
            selected_union_pos: Optional[np.ndarray] = None
            
            for selection_round in range(max_rules):
                best_candidate = None
                best_combined_auc = 0.0
                best_idx = -1
                
                for idx, cand in enumerate(candidate_pool):
                    # Try adding this candidate
                    test_set = selected + [cand]
                    try:
                        combined_auc = tools.score_risk_index([r["rule"] for r in test_set]).get("auc", 0.0)
                    except Exception:
                        combined_auc = cand.get("auc", 0.0)
                    
                    if combined_auc > best_combined_auc:
                        best_combined_auc = combined_auc
                        best_candidate = cand
                        best_idx = idx
                
                if best_candidate is not None:
                    selected.append(best_candidate)
                    if score_diversification:
                        selected_masks_pos.append(_mask_pos(best_candidate["rule"]))
                    candidate_pool.pop(best_idx)
                    if verbose and detailed_logs:
                        feat = best_candidate.get("rule", {}).get("feature", "?")
                        print(f"[Agent] Phase 2: Selected {feat} (combined AUC={best_combined_auc:.4f}). Have {len(selected)}/{max_rules}", flush=True)
                    _log("phase2_select", feature=feat, round=int(selection_round + 1), combined_auc=float(best_combined_auc))
            
            # Update retained to selected subset
            retained = selected
            retained_masks_pos = selected_masks_pos
            retained_union_pos = None
            if verbose and detailed_logs:
                print(f"[Agent] Phase 2 selection complete: {len(retained)} rules", flush=True)
        
        # =============================================================
        # PHASE 3: Try to find better rules (derived, interactions, LLM-proposed)
        #          Replace threshold rules if new rules are better
        # =============================================================
        if verbose and detailed_logs:
            print(f"[Agent] Phase 3: Searching for better rules to replace thresholds...", flush=True)
        
        # Collect candidate upgrade rules
        upgrade_candidates: List[Dict[str, Any]] = []
        
        # Helper: get current coverage analysis for prompt
        def _get_coverage_context() -> str:
            if not retained:
                return ""
            try:
                cov = tools.get_coverage_analysis(retained)
                union_cov = cov.get("union_coverage", 0)
                uncovered = cov.get("uncovered_frac", 0)
                return (
                    f"\nCurrent coverage: {union_cov:.1%} of positive cases covered, "
                    f"{uncovered:.1%} still uncovered.\n"
                    "Consider rules that might capture currently UNCOVERED positive cases.\n"
                )
            except Exception:
                return ""
        
        # 3a. LLM-proposed rules (may include diverse types)
        for it in range(iterations):
            if verbose and detailed_logs:
                print(f"[Agent] Phase 3 iteration {it+1}/{iterations}: prompting for candidates...", flush=True)
            
            # Build prompt asking for diverse rule types
            prompt = (
                INSTRUCTIONS
                + "\nVariables available:\n" + var_list + "\n"
                + "Current rules (threshold-based):\n" + json.dumps(retained) + "\n"
                + _proposal_tracking_report()
                + _get_coverage_context()
                + "\n*** GOAL ***\n"
                + "Suggest alternative rules that might be MORE predictive than simple thresholds.\n"
                + "Consider: derived ratios (e.g., HR/SBP), interactions (logical AND/OR), ranges, trends, missingness.\n"
                + "Return 1-3 candidate rules as JSON lines."
            )
            resp = chat_gpt(prompt, model_name=model_name, temperature=temperature)
            _log("llm_response", phase="fallback_upgrade", iteration=int(it + 1), chars=int(len(resp or "")))
            lines = [ln for ln in resp.splitlines() if ln.strip().startswith("{")]
            if verbose and detailed_logs:
                print(f"[Agent] Got {len(lines)} candidate lines", flush=True)
            
            for line in lines:
                if line in tried:
                    _log("proposal_reject", reason="duplicate", source="fallback_upgrade", raw_len=int(len(line)))
                    continue
                tried.append(line)
                try:
                    rule = json.loads(line)
                except Exception:
                    _log("proposal_reject", reason="invalid_json", source="fallback_upgrade", raw_len=int(len(line)))
                    continue
                try:
                    vr = tools.validate_and_sanitize_rule(rule)
                except Exception:
                    vr = {"ok": True, "rule": rule}
                if not vr.get("ok", True):
                    _log("proposal_reject", reason=str(vr.get("reason") or "invalid_rule"), source="fallback_upgrade")
                    continue
                rule = vr.get("rule", rule)
                _log(
                    "proposal_parsed",
                    source="fallback_upgrade",
                    rule_type=(rule.get("type") if isinstance(rule, dict) else None),
                    targets=_extract_rule_column_targets(rule, columns=columns_set),
                )
                if proposal_tracking:
                    for col in _extract_rule_column_targets(rule, columns=columns_set):
                        proposals_by_col[col] = int(proposals_by_col.get(col, 0)) + 1
                try:
                    m = tools.evaluate_rule_auc(rule)
                except Exception as e:
                    msg = str(e)
                    reason = "eval_exception"
                    if "Unknown feature" in msg or "Unknown variable" in msg:
                        reason = "unknown_feature"
                    _log("proposal_reject", reason=reason, source="fallback_upgrade", rule_type=(rule.get("type") if isinstance(rule, dict) else None), error=type(e).__name__)
                    _track_rejection(rule, reason)
                    continue
                auc = m.get("auc")
                if auc is None:
                    _log("proposal_reject", reason="auc_none", source="fallback_upgrade", rule_type=(rule.get("type") if isinstance(rule, dict) else None))
                    _track_rejection(rule, "auc_none")
                    continue
                if float(auc) < float(resolved_threshold):
                    _log("proposal_reject", reason="below_auc_threshold", source="fallback_upgrade", rule_type=(rule.get("type") if isinstance(rule, dict) else None), auc=float(auc), threshold=float(resolved_threshold))
                    _track_rejection(rule, f"low_auc({float(auc):.2f})", float(auc))
                    continue
                
                # Validate plausibility if enabled
                if validate_plausibility:
                    is_plausible, plaus_reason = _validate_clinical_plausibility(rule, tools, model_name)
                    if not is_plausible:
                        if verbose and detailed_logs:
                            print(f"[Agent] Rejected as implausible: {plaus_reason}", flush=True)
                        _log("proposal_reject", reason="implausible", source="fallback_upgrade", rule_type=(rule.get("type") if isinstance(rule, dict) else None), note=plaus_reason, auc=float(auc))
                        _track_rejection(rule, "implausible", float(auc))
                        continue
                
                simplified_rule = _simplify_rule_threshold(rule)
                if score_diversification:
                    reject, div_reason = _should_reject_for_score_diversification(simplified_rule)
                    if reject:
                        if verbose and detailed_logs:
                            print(f"[Agent] Rejected for score diversification: {div_reason}", flush=True)
                        _log("proposal_reject", reason="overlap", source="fallback_upgrade", rule_type=simplified_rule.get("type"), note=div_reason, auc=float(auc))
                        _track_rejection(simplified_rule, "overlap", float(auc))
                        continue
                upgrade_candidates.append({"rule": simplified_rule, "auc": float(auc)})
                _log("proposal_accept", source="fallback_upgrade", rule_type=simplified_rule.get("type"), targets=_extract_rule_column_targets(simplified_rule, columns=columns_set), auc=float(auc))
                if proposal_tracking:
                    for col in _extract_rule_column_targets(simplified_rule, columns=columns_set):
                        accepted_by_col[col] = int(accepted_by_col.get(col, 0)) + 1
                if verbose and detailed_logs:
                    cat = _get_rule_category(simplified_rule)
                    print(f"[Agent] Found upgrade candidate ({cat}) with AUC={float(auc):.3f}", flush=True)
        
        # 2b. Interaction discovery
        if discover_interactions:
            if verbose and detailed_logs:
                print("[Agent] Phase 3: Discovering feature interactions...", flush=True)
            top_features = [r["rule"].get("feature") for r in retained if r["rule"].get("feature")]
            for v in tools.list_variables()[:20]:
                if v["type"] == "numeric" and v["name"] not in top_features:
                    top_features.append(v["name"])
            
            interactions = _discover_interactions(
                tools, top_features[:15], resolved_threshold, 
                max_interactions=max_rules,
                verbose=verbose
            )
            for inter in interactions:
                if validate_plausibility:
                    is_plausible, reason = _validate_clinical_plausibility(inter["rule"], tools, model_name)
                    if not is_plausible:
                        continue
                inter["rule"] = _simplify_rule_threshold(inter["rule"])
                if score_diversification:
                    reject, reason = _should_reject_for_score_diversification(inter["rule"])
                    if reject:
                        continue
                upgrade_candidates.append(inter)
        
        # 2c. Derived rule discovery (ratios, differences)
        if enforce_diversity:
            if verbose and detailed_logs:
                print("[Agent] Phase 3: Discovering derived rules...", flush=True)
            derived_rules = _discover_derived_rules(
                tools, resolved_threshold,
                max_rules=max_rules,
                verbose=verbose
            )
            for dr in derived_rules:
                rr = _simplify_rule_threshold(dr["rule"])
                if score_diversification:
                    reject, _reason = _should_reject_for_score_diversification(rr)
                    if reject:
                        continue
                upgrade_candidates.append({"rule": rr, "auc": dr["auc"]})
        
        # =============================================================
        # PHASE 3: Replace threshold rules with better candidates
        # =============================================================
        if upgrade_candidates and verbose:
            print(f"[Agent] Phase 3: Evaluating {len(upgrade_candidates)} upgrade candidates...", flush=True)
        
        # Sort candidates by AUC descending
        upgrade_candidates.sort(key=lambda x: x.get("auc", 0), reverse=True)
        
        # Find the worst threshold rule's AUC
        threshold_rules_with_idx = [
            (i, r) for i, r in enumerate(retained) 
            if r["rule"].get("type") == "numeric_threshold"
        ]
        
        for candidate in upgrade_candidates:
            cand_auc = candidate.get("auc", 0)
            cand_type = _get_rule_category(candidate["rule"])
            
            # Skip if it's just another threshold (we want diversity)
            if cand_type == "threshold":
                continue
            
            # Find the worst threshold rule to potentially replace
            if not threshold_rules_with_idx:
                break
            
            # Sort threshold rules by AUC ascending (worst first)
            threshold_rules_with_idx.sort(key=lambda x: x[1].get("auc", 0))
            worst_idx, worst_rule = threshold_rules_with_idx[0]
            worst_auc = worst_rule.get("auc", 0)
            
            # Replace if candidate is better
            if cand_auc > worst_auc:
                if verbose and detailed_logs:
                    print(f"[Agent] Replacing threshold rule (AUC={worst_auc:.3f}) with {cand_type} (AUC={cand_auc:.3f})", flush=True)
                retained[worst_idx] = candidate
                # Remove from threshold list since it's no longer a threshold
                threshold_rules_with_idx = [
                    (i, r) for i, r in enumerate(retained) 
                    if r["rule"].get("type") == "numeric_threshold"
                ]
        
            # Final summary
            if verbose and detailed_logs:
                cats = _get_diversity_status(retained)
                print(f"[Agent] Final rule set: {len(retained)} rules. Types: {cats}", flush=True)

            # Backfill if we ended up with too few rules (common when many candidates are rejected).
            if len(retained) < max_rules:
                missing = int(max_rules - len(retained))
                if verbose and detailed_logs:
                    print(f"[Agent] Backfilling {missing} slots with deterministic threshold rules...", flush=True)
                    # Show what features are already used
                    used_feats = [r.get("rule", {}).get("feature", "?") for r in retained]
                    print(f"[Agent] Already using: {used_feats}", flush=True)
                before_count = len(retained)
                retained = _backfill_threshold_rules(retained, allow_below_threshold=False)
                added_above = len(retained) - before_count
                if verbose and added_above > 0:
                    print(f"[Agent] Backfill added {added_above} rules above AUC threshold", flush=True)
                if len(retained) < max_rules:
                    before_count = len(retained)
                    retained = _backfill_threshold_rules(retained, allow_below_threshold=True)
                    added_below = len(retained) - before_count
                    if verbose and added_below > 0:
                        print(f"[Agent] Backfill added {added_below} rules below AUC threshold", flush=True)
                if verbose and len(retained) < max_rules:
                    print(f"[Agent] WARNING: Still only {len(retained)} rules after backfill (target was {max_rules})", flush=True)

            return retained

    # LangGraph stateful implementation
    columns_set = set(map(str, tools.X.columns))
    state = {
        "retained": [],
        "candidates": [],
        "tried": set(),
        "iter": 0,
        "rejection_notes": [],
        "retained_masks_pos": [],
        "retained_union_pos": None,
        "proposals_by_col": {},
        "accepted_by_col": {},
    }
    # Allow extra proposal cycles beyond iterations when rules are still missing
    max_attempts = int(iterations)
    pbar = None
    if verbose and tqdm is not None:
        pbar = tqdm(total=max_attempts, desc="Agent iterations", leave=True, dynamic_ncols=True)

    def _pos_mask_eval() -> np.ndarray:
        y = tools.y_eval if tools.y_eval is not None else tools.y
        y01 = pd.to_numeric(y, errors="coerce").fillna(0).astype(int).values
        return (y01 == 1)

    def _mask_pos(rule: Dict[str, Any]) -> np.ndarray:
        mask = tools.rule_mask(rule, use_eval=True)
        pos = _pos_mask_eval()
        if mask.size != pos.size:
            mask = tools.rule_mask(rule, use_eval=False)
            y01 = pd.to_numeric(tools.y, errors="coerce").fillna(0).astype(int).values
            pos = (y01 == 1)
        return (mask.astype(bool) & pos.astype(bool))

    def _update_union_pos(s: dict) -> np.ndarray:
        if s.get("retained_union_pos") is None:
            masks = s.get("retained_masks_pos") or []
            if not masks:
                s["retained_union_pos"] = np.zeros(0, dtype=bool)
            else:
                u = np.zeros_like(masks[0].astype(bool), dtype=bool)
                for m in masks:
                    u = np.logical_or(u, m.astype(bool))
                s["retained_union_pos"] = u
        return s["retained_union_pos"]

    def _diversification_report(s: dict) -> str:
        if not score_diversification:
            return ""
        pos = _pos_mask_eval()
        n_pos = int(pos.sum())
        masks = s.get("retained_masks_pos") or []
        if n_pos <= 0:
            return "\nSCORE DIVERSIFICATION:\n- No positives available to compute coverage.\n"
        if not masks:
            return "\nSCORE DIVERSIFICATION:\n- Goal: propose rules that cover different positives (maximize union coverage).\n"
        u = _update_union_pos(s)
        covered = int(u.sum())
        covered_frac = float(covered / max(n_pos, 1))
        lines = [
            "\nSCORE DIVERSIFICATION (positives-only):",
            f"- Current union positive coverage: {covered}/{n_pos} = {covered_frac:.2%}",
            f"- Avoid proposing rules with Jaccard >= {float(diversify_jaccard_threshold):.2f} unless they add >= {float(diversify_min_pos_gain):.1%} new positive coverage.",
        ]
        rej = s.get("rejection_notes") or []
        if rej:
            lines.append("- Recent rejections:")
            for r in rej[-3:]:
                lines.append(f"  - {r}")
        tokens: Set[str] = set()
        for rr in s.get("retained") or []:
            rule = rr.get("rule") if isinstance(rr, dict) else None
            if isinstance(rule, dict):
                tokens |= _extract_rule_feature_tokens(rule)
        if tokens:
            show = sorted(list(tokens))[:10]
            lines.append(f"- Already-used feature/expr tokens (avoid repeats if possible): {', '.join(show)}")
        return "\n".join(lines) + "\n"

    def _proposal_tracking_report(s: dict) -> str:
        if not proposal_tracking:
            return ""
        proposals_by_col = s.get("proposals_by_col") or {}
        total_props = int(sum(int(v) for v in proposals_by_col.values()))
        if total_props <= 0:
            return (
                "\nPROPOSAL TARGETING:\n"
                "- Try to consider many different columns (avoid repeatedly reusing the same measurement).\n"
            )
        top = sorted(proposals_by_col.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:8]
        top_s = ", ".join([f"{k}({int(v)})" for k, v in top]) if top else "none"
        zeros = [c for c in sorted(columns_set) if int(proposals_by_col.get(c, 0)) == 0]
        zero_s = ", ".join(zeros[:8]) if zeros else "none"
        return (
            "\nPROPOSAL TARGETING (per column):\n"
            f"- Total parsed proposals so far: {total_props}\n"
            f"- Most targeted columns: {top_s}\n"
            f"- Never targeted yet (examples): {zero_s}\n"
            "- Prefer proposing rules using under-targeted columns, unless you have a strong reason.\n"
        )

    def propose(s: dict) -> dict:
        # Build diversity-aware prompt
        missing_cats = _get_missing_categories(s["retained"])
        diversity_hint = ""
        if enforce_diversity and missing_cats:
            # Build specific examples for missing categories
            examples = []
            if "derived" in missing_cats:
                examples.append('derived_numeric_threshold: {"type":"derived_numeric_threshold", "expr": "HR__last / SBP__last", "op": ">=", "threshold": 1}  # Shock index')
            if "composite" in missing_cats:
                examples.append('logical AND: {"type":"logical", "op": "and", "rules": [{"type":"numeric_threshold", "feature":"HR__last", "op":">=", "threshold":100}, {"type":"numeric_threshold", "feature":"SBP__last", "op":"<", "threshold":90}]}')
            if "missingness" in missing_cats:
                examples.append('missing_indicator: {"type":"missing_indicator", "feature": "Lactate__last"}  # missing lactate may indicate less sick')
            if "range" in missing_cats:
                examples.append('numeric_range: {"type":"numeric_range", "feature": "Temp__last", "low": 36, "high": 38}  # normal temperature range')
            
            diversity_hint = f"\n*** DIVERSITY REQUIRED ***\nYou have too many simple threshold rules. You MUST now propose one of these types: {', '.join(missing_cats)}.\n"
            if examples:
                diversity_hint += "Examples:\n" + "\n".join(f"  - {ex}" for ex in examples[:2]) + "\n"
        
        prompt = (
            INSTRUCTIONS
            + "\nVariables available:\n" + var_list + "\n"
            + ("Retained so far: " + json.dumps(s["retained"]) + "\n" if s["retained"] else "")
            + diversity_hint
            + _diversification_report(s)
            + _proposal_tracking_report(s)
            + "Suggest 1-3 candidate rules as JSON lines."
        )
        resp = chat_gpt(prompt, model_name=model_name, temperature=temperature)
        _log("llm_response", phase="langgraph_propose", chars=int(len(resp or "")))
        s["candidates"] = [ln for ln in resp.splitlines() if ln.strip().startswith("{")]
        _log("candidate_batch", phase="langgraph_propose", n_candidates=int(len(s["candidates"])))
        if verbose and detailed_logs:
            print(f"[Agent] Proposed {len(s['candidates'])} candidate lines", flush=True)
        return s

    def evaluate(s: dict) -> dict:
        cand_lines = s.pop("candidates", [])
        if verbose and detailed_logs:
            print(f"[Agent] Evaluating {len(cand_lines)} candidates", flush=True)
        for line in cand_lines:
            if line in s["tried"]:
                _log("proposal_reject", reason="duplicate", source="langgraph", raw_len=int(len(line)))
                continue
            s["tried"].add(line)
            try:
                rule = json.loads(line)
            except Exception:
                _log("proposal_reject", reason="invalid_json", source="langgraph", raw_len=int(len(line)))
                continue
            try:
                vr = tools.validate_and_sanitize_rule(rule)
            except Exception:
                vr = {"ok": True, "rule": rule}
            if not vr.get("ok", True):
                _log("proposal_reject", reason=str(vr.get("reason") or "invalid_rule"), source="langgraph")
                continue
            rule = vr.get("rule", rule)
            _log(
                "proposal_parsed",
                source="langgraph",
                rule_type=(rule.get("type") if isinstance(rule, dict) else None),
                targets=_extract_rule_column_targets(rule, columns=columns_set),
            )
            if proposal_tracking:
                pb = s.get("proposals_by_col") or {}
                for col in _extract_rule_column_targets(rule, columns=columns_set):
                    pb[col] = int(pb.get(col, 0)) + 1
                s["proposals_by_col"] = pb
            try:
                m = tools.evaluate_rule_auc(rule)
            except Exception as e:
                msg = str(e)
                reason = "eval_exception"
                if "Unknown feature" in msg or "Unknown variable" in msg:
                    reason = "unknown_feature"
                _log("proposal_reject", reason=reason, source="langgraph", rule_type=(rule.get("type") if isinstance(rule, dict) else None), error=type(e).__name__)
                continue
            auc = m.get("auc")
            if auc is None:
                _log("proposal_reject", reason="auc_none", source="langgraph", rule_type=(rule.get("type") if isinstance(rule, dict) else None))
                continue
            if float(auc) >= resolved_threshold:
                # Diversity enforcement: reject simple thresholds if we have too many
                if enforce_diversity:
                    should_reject, reject_reason = _should_reject_for_diversity(rule, s["retained"], enforce=True, max_rules=max_rules)
                    if should_reject:
                        if verbose and detailed_logs:
                            print(f"[Agent] Rejected for diversity: {reject_reason}", flush=True)
                        _log("proposal_reject", reason="diversity_enforcement", source="langgraph", rule_type=rule.get("type"), note=reject_reason, auc=float(auc))
                        continue

                # Score diversification: avoid redundant coverage over positives.
                if score_diversification and s.get("retained_masks_pos"):
                    cand_pos = _mask_pos(rule)
                    if cand_pos.size and int(cand_pos.sum()) > 0:
                        masks = s.get("retained_masks_pos") or []
                        max_j = max(_jaccard_similarity(cand_pos, m.astype(bool)) for m in masks) if masks else 0.0
                        u = _update_union_pos(s)
                        pos_total = int(_pos_mask_eval().sum())
                        gain = float(np.logical_and(cand_pos, np.logical_not(u)).sum() / max(pos_total, 1))
                        if max_j >= float(diversify_jaccard_threshold) and gain < float(diversify_min_pos_gain):
                            note = f"overlap rejection: max_jaccard={max_j:.2f}, new_pos_gain={gain:.3f}"
                            s["rejection_notes"] = (s.get("rejection_notes") or [])[-4:] + [note]
                            if verbose and detailed_logs:
                                print(f"[Agent] Rejected for score diversification: {note}", flush=True)
                            _log("proposal_reject", reason="overlap", source="langgraph", rule_type=rule.get("type"), note=note, auc=float(auc))
                            continue
                
                # Clinical plausibility validation (if enabled)
                if validate_plausibility:
                    is_plausible, reason = _validate_clinical_plausibility(rule, tools, model_name)
                    if not is_plausible:
                        if verbose and detailed_logs:
                            print(f"[Agent] Rejected rule as clinically implausible: {reason}", flush=True)
                        _log("proposal_reject", reason="implausible", source="langgraph", rule_type=rule.get("type"), note=reason, auc=float(auc))
                        continue
                
                # Simplify threshold for clinical interpretability
                simplified_rule = _simplify_rule_threshold(rule)
                s["retained"].append({"rule": simplified_rule, "auc": float(auc)})
                _log("proposal_accept", source="langgraph", rule_type=simplified_rule.get("type"), targets=_extract_rule_column_targets(simplified_rule, columns=columns_set), auc=float(auc))
                if proposal_tracking:
                    ab = s.get("accepted_by_col") or {}
                    for col in _extract_rule_column_targets(simplified_rule, columns=columns_set):
                        ab[col] = int(ab.get(col, 0)) + 1
                    s["accepted_by_col"] = ab
                if score_diversification:
                    mp = _mask_pos(simplified_rule)
                    if mp.size:
                        s["retained_masks_pos"] = (s.get("retained_masks_pos") or []) + [mp.astype(bool)]
                        s["retained_union_pos"] = None
                if verbose and detailed_logs:
                    cat = _get_rule_category(simplified_rule)
                    print(f"[Agent] Accepted {cat} rule with AUC={float(auc):.3f}. Retained={len(s['retained'])}/{max_rules}", flush=True)
                if len(s["retained"]) >= max_rules:
                    break
            else:
                _log("proposal_reject", reason="below_auc_threshold", source="langgraph", rule_type=(rule.get("type") if isinstance(rule, dict) else None), auc=float(auc), threshold=float(resolved_threshold))
        s["iter"] += 1
        if pbar is not None:
            try:
                if s["iter"] <= max_attempts:
                    pbar.update(1)
                pbar.set_postfix({"rules": len(s.get("retained", []))})
            except Exception:
                pass
        return s

    def should_continue(s: dict) -> str:
        if len(s["retained"]) >= max_rules:
            return END
        if s["iter"] >= max_attempts:
            return END
        return "propose"

    g = StateGraph(dict)
    g.add_node("propose", propose)
    g.add_node("evaluate", evaluate)
    g.set_entry_point("propose")
    g.add_edge("propose", "evaluate")
    g.add_conditional_edges("evaluate", should_continue, {END: END, "propose": "propose"})
    app = g.compile()

    # Prevent GraphRecursionError by setting an explicit recursion limit tied to our stop condition.
    # Each loop does propose -> evaluate (2 steps), so budget generously.
    recursion_limit = max(100, 2 * int(max_attempts) + 20)

    def _is_graph_recursion_error(exc: BaseException) -> bool:
        # Avoid hard dependency on langgraph.errors in environments where the import surface differs.
        return exc.__class__.__name__ == "GraphRecursionError"

    out = None
    try:
        out = app.invoke(state, config={"recursion_limit": recursion_limit})
    except Exception as e:
        # If recursion is hit, do NOT retry invoke() (it can just hit a different default limit).
        if _is_graph_recursion_error(e):
            if verbose and detailed_logs:
                print(
                    f"[Agent] LangGraph recursion limit hit (limit={recursion_limit}); "
                    "continuing with deterministic fallback rules.",
                    flush=True,
                )
            out = {"retained": []}
        else:
            # If config isn't supported (API differences), try a plain invoke once.
            try:
                out = app.invoke(state)
            except Exception as e2:
                if verbose and detailed_logs and _is_graph_recursion_error(e2):
                    print("[Agent] LangGraph recursion limit hit; continuing with deterministic fallback rules.", flush=True)
                out = {"retained": []}
    finally:
        if pbar is not None:
            try:
                if pbar.n < pbar.total:
                    pbar.update(pbar.total - pbar.n)
                pbar.close()
            except Exception:
                pass

    # Interaction discovery phase (if enabled)
    retained = out.get("retained", [])
    # Initialize diversification bookkeeping for post-graph augmentation steps.
    retained_masks_pos: List[np.ndarray] = []
    retained_union_pos: np.ndarray | None = None
    if score_diversification and retained:
        for rr in retained:
            rule = rr.get("rule") if isinstance(rr, dict) else None
            if isinstance(rule, dict):
                retained_masks_pos.append(_mask_pos(rule).astype(bool))

    def _post_should_reject(rule: Dict[str, Any]) -> bool:
        if not score_diversification or not retained_masks_pos:
            return False
        cand_pos = _mask_pos(rule).astype(bool)
        if cand_pos.size == 0 or int(cand_pos.sum()) == 0:
            return False
        nonlocal retained_union_pos
        if retained_union_pos is None:
            u = np.zeros_like(cand_pos, dtype=bool)
            for m in retained_masks_pos:
                u = np.logical_or(u, m)
            retained_union_pos = u
        max_j = max(_jaccard_similarity(cand_pos, m) for m in retained_masks_pos)
        pos_total = int(_pos_mask_eval().sum())
        gain = float(np.logical_and(cand_pos, np.logical_not(retained_union_pos)).sum() / max(pos_total, 1))
        return bool(max_j >= float(diversify_jaccard_threshold) and gain < float(diversify_min_pos_gain))

    if discover_interactions and len(retained) > 0 and len(retained) < max_rules:
        if verbose and detailed_logs:
            print("[Agent] Discovering feature interactions...", flush=True)
        top_features = [r["rule"].get("feature") for r in retained if r["rule"].get("feature")]
        # Add more features from variable list
        for v in tools.list_variables()[:20]:
            if v["type"] == "numeric" and v["name"] not in top_features:
                top_features.append(v["name"])
        
        interactions = _discover_interactions(
            tools, top_features[:15], resolved_threshold,
            max_interactions=max(1, max_rules - len(retained)),
            verbose=verbose
        )
        for inter in interactions:
            if len(retained) >= max_rules:
                break
            # Validate interaction plausibility (if enabled)
            if validate_plausibility:
                is_plausible, reason = _validate_clinical_plausibility(inter["rule"], tools, model_name)
                if not is_plausible:
                    continue
            # Simplify threshold for clinical interpretability
            inter["rule"] = _simplify_rule_threshold(inter["rule"])
            if _post_should_reject(inter["rule"]):
                continue
            retained.append(inter)
            if score_diversification:
                retained_masks_pos.append(_mask_pos(inter["rule"]).astype(bool))
                retained_union_pos = None
            if verbose and detailed_logs:
                print(f"[Agent] Added interaction rule with AUC={inter['auc']:.3f}", flush=True)
        out["retained"] = retained
    
    # Derived rule discovery phase (ratios, differences) if diversity still lacking
    retained = out.get("retained", [])
    if enforce_diversity and len(retained) < max_rules:
        counts = _get_diversity_status(retained)
        if counts.get("derived", 0) == 0:
            if verbose and detailed_logs:
                print("[Agent] Discovering derived rules (ratios, differences)...", flush=True)
            derived_rules = _discover_derived_rules(
                tools, resolved_threshold,
                max_rules=max(1, max_rules - len(retained)),
                verbose=verbose
            )
            for dr in derived_rules:
                if len(retained) >= max_rules:
                    break
                rr = _simplify_rule_threshold(dr["rule"])
                if _post_should_reject(rr):
                    continue
                retained.append({"rule": rr, "auc": dr["auc"]})
                if score_diversification:
                    retained_masks_pos.append(_mask_pos(rr).astype(bool))
                    retained_union_pos = None
                if verbose and detailed_logs:
                    print(f"[Agent] Added derived rule: {dr.get('desc', 'ratio/diff')} with AUC={dr['auc']:.3f}", flush=True)
            out["retained"] = retained

    # If we still have too few rules, backfill deterministically with strong threshold rules.
    retained = out.get("retained", [])
    if retained and len(retained) < max_rules:
        missing = int(max_rules - len(retained))
        if verbose and detailed_logs:
            print(f"[Agent] Backfilling {missing} slots with deterministic threshold rules...", flush=True)
        retained = _backfill_threshold_rules(retained, allow_below_threshold=False)
        if len(retained) < max_rules:
            retained = _backfill_threshold_rules(retained, allow_below_threshold=True)
        out["retained"] = retained

    # If nothing was retained, fall back to deterministic median-threshold rules
    if not out.get("retained"):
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
            # Simplify thresholds for clinical interpretability
            out["retained"] = [{"rule": _simplify_rule_threshold(r), "auc": float(a)} for a, r in scored[:max_rules]]
        except Exception:
            out["retained"] = []
    try:
        out["retained"] = _pad_to_max_rules(out.get("retained") or [])
    except Exception:
        pass
    if verbose and detailed_logs:
        try:
            counts = _get_diversity_status(out.get("retained") or [])
            print(f"[Agent] Final retained rules: n={len(out.get('retained') or [])}, categories={counts}", flush=True)
        except Exception:
            pass
    return out["retained"]
