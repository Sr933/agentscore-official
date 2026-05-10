from __future__ import annotations

import itertools
import json
import math
import os
import re
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from .llm_client import chat_gpt
from .tools import DatasetSummary

__all__ = [
    "_jaccard_similarity",
    "_extract_rule_feature_tokens",
    "_extract_rule_column_targets",
    "FEATURE_SUFFIX_PREFERENCE",
    "CLINICAL_ROUNDING_RULES",
    "_round_clinical_threshold",
    "_simplify_rule_threshold",
    "_get_feature_preference_score",
    "compute_adaptive_threshold",
    "RULE_TYPE_CATEGORIES",
    "MAX_SIMPLE_THRESHOLDS",
    "MIN_DIVERSE_RULES",
    "_get_rule_category",
    "_get_diversity_status",
    "_get_missing_categories",
    "_should_reject_for_diversity",
    "_validate_clinical_plausibility",
    "_get_feature_correlations",
    "_discover_interactions",
    "_discover_derived_rules",
]

def _jaccard_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard similarity between two boolean arrays."""
    if a.size == 0 or b.size == 0:
        return 0.0
    aa = a.astype(bool, copy=False)
    bb = b.astype(bool, copy=False)
    inter = int(np.logical_and(aa, bb).sum())
    union = int(np.logical_or(aa, bb).sum())
    return float(inter / union) if union > 0 else 0.0


def _extract_rule_feature_tokens(rule: Dict[str, Any]) -> Set[str]:
    """Extract feature/expr tokens from a rule for 'novelty' prompting."""
    out: Set[str] = set()
    if not isinstance(rule, dict):
        return out
    rtype = rule.get("type")
    if rtype in {
        "numeric_threshold",
        "numeric_range",
        "binary_true",
        "missing_indicator",
        "quantile_threshold",
        "zscore_threshold",
        "categorical_in",
    }:
        feat = rule.get("feature")
        if isinstance(feat, str) and feat:
            out.add(feat)
    if rtype == "percent_change":
        for k in ("feature_t0", "feature_t1"):
            feat = rule.get(k)
            if isinstance(feat, str) and feat:
                out.add(feat)
    if rtype == "derived_numeric_threshold":
        expr = rule.get("expr")
        if isinstance(expr, str) and expr:
            out.add(expr)
    if rtype == "count_present":
        feats = rule.get("features")
        if isinstance(feats, list):
            for f in feats:
                if isinstance(f, str) and f:
                    out.add(f)
    if rtype == "logical":
        subs = rule.get("rules")
        if isinstance(subs, list):
            for sr in subs:
                if isinstance(sr, dict):
                    out |= _extract_rule_feature_tokens(sr)
    return out


_EXPR_NAME_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _extract_rule_column_targets(rule: Dict[str, Any], *, columns: Set[str]) -> Set[str]:
    """Return the set of *dataset column names* a rule targets (for proposal tracking)."""
    out: Set[str] = set()
    if not isinstance(rule, dict):
        return out
    rtype = rule.get("type")
    if rtype in {
        "numeric_threshold",
        "numeric_range",
        "binary_true",
        "missing_indicator",
        "quantile_threshold",
        "zscore_threshold",
        "categorical_in",
    }:
        feat = rule.get("feature")
        if isinstance(feat, str) and feat in columns:
            out.add(feat)
        return out
    if rtype == "percent_change":
        for k in ("feature_t0", "feature_t1"):
            feat = rule.get(k)
            if isinstance(feat, str) and feat in columns:
                out.add(feat)
        return out
    if rtype == "derived_numeric_threshold":
        expr = rule.get("expr")
        if isinstance(expr, str) and expr:
            for name in _EXPR_NAME_RE.findall(expr):
                if name in columns:
                    out.add(name)
        return out
    if rtype == "count_present":
        feats = rule.get("features")
        if isinstance(feats, list):
            for f in feats:
                if isinstance(f, str) and f in columns:
                    out.add(f)
        return out
    if rtype == "logical":
        subs = rule.get("rules")
        if isinstance(subs, list):
            for sr in subs:
                if isinstance(sr, dict):
                    out |= _extract_rule_column_targets(sr, columns=columns)
        return out
    return out


# ---- Feature type preferences for clinical interpretability ----
# Derived feature suffixes ranked by clinical preference (most preferred first)
FEATURE_SUFFIX_PREFERENCE = {
    # Raw values - most clinically interpretable
    "__last": 1,      # Most recent value - very clinical
    "__first": 2,     # Initial value - clinical baseline
    "__min": 3,       # Worst/best case depending on direction
    "__max": 4,       # Worst/best case depending on direction
    "__mean": 5,      # Average - moderately interpretable
    # Derived statistics - harder to interpret clinically
    "__std": 10,      # Variability - less intuitive
    "__slope": 10,    # Trend - can be useful but values are odd
    "__pctchg_last_first": 10,  # Percent change - useful but complex
}

# Features that should have "clinical" thresholds (not arbitrary decimals)
CLINICAL_ROUNDING_RULES = {
    # Vital signs - round to whole numbers or simple decimals
    "HR": 5,          # Round to nearest 5 (e.g., 85, 90, 95)
    "SBP": 5,         # Blood pressure to nearest 5
    "DBP": 5,
    "MAP": 5,
    "Temp": 0.5,      # Temperature to nearest 0.5
    "RR": 2,          # Respiratory rate to nearest 2
    "SpO2": 1,        # Oxygen saturation to nearest 1
    "O2Sat": 1,
    # Labs - round appropriately
    "Hgb": 0.5,       # Hemoglobin to nearest 0.5
    "Hct": 1,         # Hematocrit to nearest 1
    "WBC": 0.5,       # WBC to nearest 0.5
    "Platelets": 10,  # Platelets to nearest 10
    "Creatinine": 0.1,
    "BUN": 1,
    "Glucose": 5,
    "Sodium": 1,
    "Potassium": 0.1,
    "Calcium": 0.1,
    "Magnesium": 0.1,
    "Lactate": 0.5,
    "pH": 0.05,
    "pCO2": 2,
    "pO2": 5,
    "HCO3": 1,
    "Bilirubin": 0.5,
    "Albumin": 0.1,
    "INR": 0.1,
    # Default for derived statistics
    "__std": 0.1,     # Standard deviations round to 0.1
    "__slope": 0.01,  # Slopes round to 0.01
    "__pctchg": 5,    # Percent changes round to 5%
}


def _round_clinical_threshold(feature: str, value: float) -> float:
    """Round a threshold to a clinically meaningful value.
    
    This makes thresholds like 0.32250498 become 0.3 for easier memorization.
    """
    if value == 0 or not math.isfinite(value):
        return value
    
    # Check for feature-specific rounding
    base_feature = feature.split("__")[0] if "__" in feature else feature
    
    # Try base feature first
    if base_feature in CLINICAL_ROUNDING_RULES:
        step = CLINICAL_ROUNDING_RULES[base_feature]
    # Then check for suffix-based rounding
    elif "__std" in feature:
        step = CLINICAL_ROUNDING_RULES.get("__std", 0.1)
    elif "__slope" in feature:
        step = CLINICAL_ROUNDING_RULES.get("__slope", 0.01)
    elif "__pctchg" in feature:
        step = CLINICAL_ROUNDING_RULES.get("__pctchg", 5)
    else:
        # Default: round to 1-2 significant figures
        magnitude = 10 ** math.floor(math.log10(abs(value)))
        step = magnitude / 2  # Round to half of magnitude
    
    # Round to nearest step
    rounded = round(value / step) * step
    
    # Clean up floating point artifacts
    if step >= 1:
        return round(rounded)
    else:
        # Determine decimal places from step
        decimals = max(0, -math.floor(math.log10(step)))
        return round(rounded, decimals)


def _simplify_rule_threshold(rule: Dict[str, Any]) -> Dict[str, Any]:
    """Simplify thresholds in a rule to clinically meaningful values."""
    rule = rule.copy()
    rtype = rule.get("type", "")
    
    if rtype == "numeric_threshold":
        if "threshold" in rule and "feature" in rule:
            rule["threshold"] = _round_clinical_threshold(rule["feature"], rule["threshold"])
    elif rtype == "numeric_range":
        if "low" in rule and "feature" in rule:
            rule["low"] = _round_clinical_threshold(rule["feature"], rule["low"])
        if "high" in rule and "feature" in rule:
            rule["high"] = _round_clinical_threshold(rule["feature"], rule["high"])
    elif rtype == "derived_numeric_threshold":
        if "threshold" in rule:
            # For derived, use generic rounding
            val = rule["threshold"]
            if val != 0 and math.isfinite(val):
                magnitude = 10 ** math.floor(math.log10(abs(val)))
                step = magnitude / 2
                rule["threshold"] = round(round(val / step) * step, 2)
    elif rtype == "logical":
        # Recursively simplify sub-rules
        if "rules" in rule:
            rule["rules"] = [_simplify_rule_threshold(r) for r in rule["rules"]]
    
    return rule


def _get_feature_preference_score(feature: str) -> int:
    """Score a feature by clinical interpretability (lower = better)."""
    for suffix, score in FEATURE_SUFFIX_PREFERENCE.items():
        if feature.endswith(suffix):
            return score
    return 0  # Raw feature with no suffix - best


# ---- Adaptive AUC threshold strategies ----
def compute_adaptive_threshold(
    tools: DatasetSummary,
    strategy: str = "univariate_relative",
    base_threshold: float = 0.55,
    margin: float = 0.03,
) -> float:
    """Compute an adaptive AUC threshold based on dataset characteristics.
    
    Strategies:
        - "fixed": Use base_threshold directly (default behavior)
        - "univariate_relative": threshold = max(base_threshold, best_univariate_auc - margin)
        - "prevalence_adjusted": Adjust based on outcome prevalence (harder threshold for balanced data)
        - "percentile": Use the Xth percentile of univariate AUCs as threshold
    
    Args:
        tools: DatasetSummary for the dataset
        strategy: One of "fixed", "univariate_relative", "prevalence_adjusted", "percentile"
        base_threshold: Minimum threshold floor (used differently per strategy)
        margin: For "univariate_relative", how far below best univariate AUC to set threshold
    
    Returns:
        Computed AUC threshold
    """
    if strategy == "fixed":
        return base_threshold
    
    # Get univariate feature importance to understand dataset difficulty
    try:
        top_features = tools.get_feature_importance_univariate(top_k=20)
    except Exception:
        top_features = []
    
    if not top_features:
        return base_threshold
    
    univariate_aucs = [f.get("auc", 0.5) for f in top_features if f.get("auc")]
    
    if strategy == "univariate_relative":
        # Set threshold relative to best univariate predictor
        # This ensures we accept rules that are competitive with simple features
        best_uni = max(univariate_aucs) if univariate_aucs else 0.5
        # Threshold is slightly below the best univariate (to allow diverse rules)
        # but never below the base_threshold
        adaptive = max(base_threshold, best_uni - margin)
        # Cap at reasonable level to avoid being too strict
        return min(adaptive, 0.75)
    
    elif strategy == "prevalence_adjusted":
        # For imbalanced datasets, AUC can be misleadingly high
        # Adjust threshold based on prevalence
        prevalence = tools.outcome_prevalence()
        imbalance_factor = min(prevalence, 1 - prevalence) * 2  # 0 to 1, 1=balanced
        # More balanced = harder threshold; very imbalanced = lower threshold
        adjusted = base_threshold + 0.1 * imbalance_factor
        return min(adjusted, 0.75)
    
    elif strategy == "percentile":
        # Accept rules in top X% of univariate AUCs
        # base_threshold here represents the percentile (e.g., 0.7 = top 30%)
        import numpy as np
        if len(univariate_aucs) < 3:
            return base_threshold
        percentile_value = np.percentile(univariate_aucs, base_threshold * 100)
        return max(0.52, percentile_value)  # Floor at slightly better than random
    
    return base_threshold


# ---- Rule type categories for diversity enforcement ----
RULE_TYPE_CATEGORIES = {
    "threshold": {"numeric_threshold", "zscore_threshold", "quantile_threshold"},
    "range": {"numeric_range"},
    "missingness": {"missing_indicator"},
    "categorical": {"categorical_in", "binary_true"},
    "derived": {"derived_numeric_threshold"},
    "composite": {"count_present", "logical"},
    "temporal": {"percent_change"},
}

# Diversity settings
MAX_SIMPLE_THRESHOLDS = 5  # Allow up to 5 simple thresholds
MIN_DIVERSE_RULES = 2      # Require at least 2 non-threshold rules in final set


def _get_rule_category(rule: Dict[str, Any]) -> str:
    """Get the category of a rule for diversity tracking."""
    rtype = rule.get("type", "")
    for cat, types in RULE_TYPE_CATEGORIES.items():
        if rtype in types:
            return cat
    return "threshold"  # default


def _get_diversity_status(retained: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count rules per category."""
    counts = {cat: 0 for cat in RULE_TYPE_CATEGORIES}
    for item in retained:
        cat = _get_rule_category(item.get("rule", {}))
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def _get_missing_categories(retained: List[Dict[str, Any]], min_per_category: int = 1) -> List[str]:
    """Return categories that need more rules."""
    counts = _get_diversity_status(retained)
    # Prioritize categories that are underrepresented
    missing = [cat for cat, cnt in counts.items() if cnt < min_per_category]
    return missing


def _should_reject_for_diversity(rule: Dict[str, Any], retained: List[Dict[str, Any]], enforce: bool = True, max_rules: int = 8) -> Tuple[bool, str]:
    """Check if a rule should be rejected to enforce diversity.
    
    Only rejects simple thresholds if:
    1. We already have MAX_SIMPLE_THRESHOLDS simple thresholds
    2. We have NO derived rules AND NO composite rules
    3. We still have room for more rules (to allow diversity)
    
    Returns (should_reject, reason).
    """
    if not enforce:
        return False, ""
    
    cat = _get_rule_category(rule)
    counts = _get_diversity_status(retained)
    total_rules = len(retained)
    
    # Only enforce diversity if we have room for more rules
    # (don't reject thresholds if we're near max_rules with no alternatives)
    rules_remaining = max_rules - total_rules
    
    # Reject simple threshold rules only if ALL conditions are met:
    # 1. This is a threshold rule
    # 2. We already have >= MAX_SIMPLE_THRESHOLDS thresholds
    # 3. We have ZERO derived AND ZERO composite rules
    # 4. We have at least 2 slots remaining (to fill with diverse rules)
    if cat == "threshold":
        has_too_many_thresholds = counts.get("threshold", 0) >= MAX_SIMPLE_THRESHOLDS
        has_no_diversity = counts.get("derived", 0) == 0 and counts.get("composite", 0) == 0
        has_room_for_diversity = rules_remaining >= 2
        
        if has_too_many_thresholds and has_no_diversity and has_room_for_diversity:
            return True, f"Too many simple thresholds ({counts['threshold']}). Need derived or composite rules."
    
    return False, ""


def _validate_clinical_plausibility(
    rule: Dict[str, Any],
    tools: DatasetSummary,
    model_name: str = "gpt-4o",
) -> Tuple[bool, str]:
    """Use LLM to validate if a rule is clinically plausible.
    
    Returns (is_plausible, reason).
    """
    rule_json = json.dumps(rule)
    
    prompt = (
        "You are a clinical expert reviewing a proposed risk prediction rule.\n"
        "Evaluate if this rule is clinically plausible and meaningful.\n"
        "Consider:\n"
        "1. Does the direction make clinical sense? (e.g., higher age -> higher mortality risk)\n"
        "2. Are the thresholds within physiologically reasonable ranges?\n"
        "3. Would a clinician find this rule interpretable and actionable?\n"
        f"\nRule: {rule_json}\n"
        "\nRespond with ONLY a JSON object: {\"plausible\": true/false, \"reason\": \"brief explanation\"}"
    )
    
    try:
        resp = chat_gpt(prompt, model_name=model_name, temperature=0.1)
        result = json.loads(resp.strip())
        return bool(result.get("plausible", True)), result.get("reason", "")
    except Exception:
        # Default to accepting if validation fails
        return True, "validation_skipped"


def _get_feature_correlations(
    tools: DatasetSummary,
    features: List[str],
    threshold: float = 0.7,
) -> Dict[str, List[str]]:
    """Find highly correlated feature pairs to avoid redundant selections.
    
    Returns a dict mapping each feature to a list of correlated features.
    """
    correlations: Dict[str, List[str]] = {f: [] for f in features}
    
    try:
        # Get numeric data for the features
        X_num = tools._X_num[[f for f in features if f in tools._X_num.columns]]
        if X_num.empty or len(X_num.columns) < 2:
            return correlations
        
        corr_matrix = X_num.corr()
        for f1 in features:
            if f1 not in corr_matrix.columns:
                continue
            for f2 in features:
                if f2 not in corr_matrix.columns or f1 >= f2:
                    continue
                corr_val = abs(corr_matrix.loc[f1, f2])
                if corr_val >= threshold:
                    correlations[f1].append(f2)
                    correlations[f2].append(f1)
    except Exception:
        pass
    
    return correlations


def _discover_interactions(
    tools: DatasetSummary,
    top_features: List[str],
    auc_threshold: float = 0.6,
    max_interactions: int = 3,
    verbose: bool = False,
    include_or: bool = True,
    correlation_threshold: float = 0.7,
) -> List[Dict[str, Any]]:
    """Discover synergistic 2-way feature interactions using logical AND/OR rules.
    
    Tests pairs of top univariate features to find combinations that perform
    better than either feature alone. Skips highly correlated pairs for AND
    (redundant) but allows them for OR (complementary coverage).
    
    Args:
        include_or: If True, also test OR combinations for complementary coverage.
        correlation_threshold: Skip AND combinations for pairs with |r| >= this.
    """
    interactions = []
    detailed_logs = os.environ.get("AGENTSCORE_DETAILED_LOGS", "0").lower() in {"1", "true", "yes", "on"}
    
    # Get univariate AUCs for comparison
    univariate_aucs = {}
    for feat in top_features:
        try:
            summ = tools.get_variable_summary(feat)
            thr = summ.get("overall", {}).get("median")
            if thr is None:
                continue
            # Round threshold to clinical value
            thr_rounded = _round_clinical_threshold(feat, float(thr))
            rule = {"type": "numeric_threshold", "feature": feat, "op": ">=", "threshold": thr_rounded}
            m = tools.evaluate_rule_auc(rule)
            if m.get("auc"):
                univariate_aucs[feat] = (float(m["auc"]), rule)
        except Exception:
            continue
    
    # Build correlation map to avoid redundant AND pairs
    feat_list = list(univariate_aucs.keys())
    correlations = _get_feature_correlations(tools, feat_list, threshold=correlation_threshold)
    
    # Test all pairs with both AND and OR
    for f1, f2 in itertools.combinations(feat_list[:10], 2):  # Limit to top 10
        if len(interactions) >= max_interactions * 2:  # Allow more candidates, filter later
            break
        
        auc1, rule1 = univariate_aucs[f1]
        auc2, rule2 = univariate_aucs[f2]
        is_correlated = f2 in correlations.get(f1, [])
        
        # Test AND combination (skip if highly correlated - redundant)
        if not is_correlated:
            combo_rule = {
                "type": "logical",
                "op": "and",
                "rules": [rule1, rule2]
            }
            
            try:
                m = tools.evaluate_rule_auc(combo_rule)
                combo_auc = m.get("auc")
                if combo_auc is not None:
                    # Check if combination is better than max of individuals
                    max_uni = max(auc1, auc2)
                    if float(combo_auc) > max_uni + 0.02 and float(combo_auc) >= auc_threshold:
                        interactions.append({
                            "rule": combo_rule,
                            "auc": float(combo_auc),
                            "synergy": float(combo_auc) - max_uni,
                            "op_type": "and",
                        })
                        if verbose and detailed_logs:
                            print(f"[Agent] Found interaction: {f1} AND {f2}, AUC={combo_auc:.3f} (synergy +{float(combo_auc)-max_uni:.3f})", flush=True)
            except Exception:
                pass
        
        # Test OR combination (can capture complementary coverage, especially for correlated features)
        if include_or:
            or_rule = {
                "type": "logical",
                "op": "or",
                "rules": [rule1, rule2]
            }
            
            try:
                m = tools.evaluate_rule_auc(or_rule)
                or_auc = m.get("auc")
                if or_auc is not None:
                    max_uni = max(auc1, auc2)
                    # OR often has lower AUC but better coverage; require smaller lift
                    if float(or_auc) > max_uni + 0.01 and float(or_auc) >= auc_threshold:
                        interactions.append({
                            "rule": or_rule,
                            "auc": float(or_auc),
                            "synergy": float(or_auc) - max_uni,
                            "op_type": "or",
                        })
                        if verbose and detailed_logs:
                            print(f"[Agent] Found interaction: {f1} OR {f2}, AUC={or_auc:.3f} (synergy +{float(or_auc)-max_uni:.3f})", flush=True)
            except Exception:
                pass
    
    # Sort by synergy
    interactions.sort(key=lambda x: x.get("synergy", 0), reverse=True)
    return interactions[:max_interactions]


def _discover_derived_rules(
    tools: DatasetSummary,
    auc_threshold: float = 0.55,
    max_rules: int = 3,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Discover derived rules (ratios, differences) from numeric features.
    
    Automatically tests clinically meaningful combinations.
    """
    derived_rules = []
    detailed_logs = os.environ.get("AGENTSCORE_DETAILED_LOGS", "0").lower() in {"1", "true", "yes", "on"}
    vars_info = tools.list_variables()
    numeric_vars = [v["name"] for v in vars_info if v.get("type") == "numeric"]
    
    # Group features by base name to find related features
    base_groups = {}
    for v in numeric_vars:
        base = v.split("__")[0] if "__" in v else v
        if base not in base_groups:
            base_groups[base] = []
        base_groups[base].append(v)
    
    # Common clinical ratios to try
    ratio_pairs = [
        # Shock index variants
        ("HR__last", "SBP__last", ">=", 1.0, "Shock index (HR/SBP)"),
        ("HR__max", "SBP__min", ">=", 1.2, "Worst shock index"),
        # Renal function
        ("BUN__last", "Creatinine__last", ">=", 20, "BUN/Cr ratio"),
        # Oxygenation
        ("SpO2__last", "FiO2__last", "<=", 300, "SpO2/FiO2 ratio"),  # P/F-like
    ]
    
    for f1, f2, op, thr, desc in ratio_pairs:
        if f1 in numeric_vars and f2 in numeric_vars:
            rule = {
                "type": "derived_numeric_threshold",
                "expr": f"{f1} / {f2}",
                "op": op,
                "threshold": thr,
            }
            try:
                m = tools.evaluate_rule_auc(rule)
                auc = m.get("auc")
                if auc and float(auc) >= auc_threshold:
                    derived_rules.append({"rule": rule, "auc": float(auc), "desc": desc})
                    if verbose and detailed_logs:
                        print(f"[Agent] Found derived rule: {desc}, AUC={auc:.3f}", flush=True)
            except Exception:
                pass
    
    # Try differences for temporal features (first vs last)
    for base, feats in base_groups.items():
        first_f = f"{base}__first"
        last_f = f"{base}__last"
        if first_f in feats and last_f in feats:
            # Get data to compute meaningful thresholds
            try:
                first_stats = tools.describe_variable(first_f)
                last_stats = tools.describe_variable(last_f)
                
                # Calculate the median difference as a potential threshold
                first_median = first_stats.get("median", first_stats.get("mean", 0))
                last_median = last_stats.get("median", last_stats.get("mean", 0))
                median_diff = last_median - first_median
                
                # Also try clinically meaningful thresholds based on feature
                clinical_thresholds = [0]  # default: any change
                if "HR" in base:
                    clinical_thresholds = [-10, 0, 10, 20]  # HR changes
                elif "Temp" in base:
                    clinical_thresholds = [-0.5, 0, 0.5, 1.0]  # Temp changes
                elif "SBP" in base or "MAP" in base:
                    clinical_thresholds = [-20, -10, 0, 10]  # BP changes
                elif "SpO2" in base:
                    clinical_thresholds = [-5, -2, 0]  # SpO2 drops
                elif "Resp" in base:
                    clinical_thresholds = [0, 5, 10]  # RR increases
                else:
                    # Use percentiles of the difference
                    clinical_thresholds = [0, median_diff * 0.5, median_diff] if median_diff != 0 else [0]
                
                for thr in clinical_thresholds:
                    # Test increase/positive change
                    rule_inc = {
                        "type": "derived_numeric_threshold",
                        "expr": f"{last_f} - {first_f}",
                        "op": ">=",
                        "threshold": _round_clinical_threshold(base, thr),
                    }
                    try:
                        m = tools.evaluate_rule_auc(rule_inc)
                        auc = m.get("auc")
                        if auc and float(auc) >= auc_threshold:
                            derived_rules.append({
                                "rule": _simplify_rule_threshold(rule_inc),
                                "auc": float(auc),
                                "desc": f"{base} change >= {thr}"
                            })
                            if verbose and detailed_logs:
                                print(f"[Agent] Found derived rule: {base} change >= {thr}, AUC={auc:.3f}", flush=True)
                    except Exception:
                        pass
                    
                    # Test decrease/negative change (flip threshold sign)
                    if thr != 0:
                        rule_dec = {
                            "type": "derived_numeric_threshold",
                            "expr": f"{last_f} - {first_f}",
                            "op": "<=",
                            "threshold": _round_clinical_threshold(base, -abs(thr)),
                        }
                        try:
                            m = tools.evaluate_rule_auc(rule_dec)
                            auc = m.get("auc")
                            if auc and float(auc) >= auc_threshold:
                                derived_rules.append({
                                    "rule": _simplify_rule_threshold(rule_dec),
                                    "auc": float(auc),
                                    "desc": f"{base} decreased by {abs(thr)}"
                                })
                                if verbose and detailed_logs:
                                    print(f"[Agent] Found derived rule: {base} decrease <= {-abs(thr)}, AUC={auc:.3f}", flush=True)
                        except Exception:
                            pass
            except Exception:
                pass
    
    # Sort by AUC
    derived_rules.sort(key=lambda x: x.get("auc", 0), reverse=True)
    return derived_rules[:max_rules]
