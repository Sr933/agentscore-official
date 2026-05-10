from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .agents.llm_client import get_llm_usage_stats, reset_llm_usage_stats
from .agents.tools import DatasetSummary
from .chat_override import ChatFn, temporary_chat_function
from .scoring import apply_score_spec, eval_prob_metrics


@dataclass
class AgentScoreConfig:
    model_name: str = "gpt-4o"
    feature_max_rules: int = 6
    feature_iterations: int = 100
    feature_auc_threshold: float | str = 0.6
    score_refine_steps: int = 10
    temperature: float = 1.0
    validate_clinical_plausibility: bool = True
    discover_interactions: bool = True
    enforce_diversity: bool = True
    score_diversification: bool = True
    diversify_jaccard_threshold: float = 0.95
    diversify_min_pos_gain: float = 0.001
    proposal_tracking: bool = True
    verbose: bool = True
    task_description: str = ""


def _to_dataframe(X: pd.DataFrame | np.ndarray, *, name: str) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    if isinstance(X, np.ndarray):
        if X.ndim != 2:
            raise ValueError(f"{name} must be 2D.")
        cols = [f"feature_{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=cols)
    raise TypeError(f"{name} must be a pandas DataFrame or numpy array.")


def _to_series(y: pd.Series | np.ndarray, *, name: str) -> pd.Series:
    if isinstance(y, pd.Series):
        out = y.copy()
    elif isinstance(y, np.ndarray):
        if y.ndim != 1:
            raise ValueError(f"{name} must be 1D.")
        out = pd.Series(y, name=name)
    else:
        raise TypeError(f"{name} must be a pandas Series or numpy array.")
    return pd.to_numeric(out, errors="coerce").fillna(0).astype(int)


def _format_rule(rule: Dict[str, Any], *, X_ref: pd.DataFrame | None = None) -> str:
    rtype = rule.get("type")
    if rtype == "numeric_threshold":
        return f"{rule.get('feature')} {rule.get('op')} {rule.get('threshold')}"
    if rtype == "numeric_range":
        return f"{rule.get('feature')} in [{rule.get('low')}, {rule.get('high')}]"
    if rtype == "missing_indicator":
        return f"{rule.get('feature')} is missing"
    if rtype == "categorical_in":
        return f"{rule.get('feature')} in {rule.get('in')}"
    if rtype == "binary_true":
        return f"{rule.get('feature')} is true/non-zero"
    if rtype == "quantile_threshold":
        feat = rule.get("feature")
        q = rule.get("q")
        if isinstance(X_ref, pd.DataFrame) and isinstance(feat, str) and feat in X_ref.columns and q is not None:
            try:
                thr = float(pd.to_numeric(X_ref[feat], errors="coerce").quantile(float(q)))
                return f"{feat} {rule.get('op')} {thr:.3f} (q={q})"
            except Exception:
                pass
        return f"{rule.get('feature')} {rule.get('op')} quantile(q={rule.get('q')})"
    if rtype == "zscore_threshold":
        return f"z({rule.get('feature')}) {rule.get('op')} {rule.get('z')}"
    if rtype == "derived_numeric_threshold":
        return f"({rule.get('expr')}) {rule.get('op')} {rule.get('threshold')}"
    if rtype == "count_present":
        return f"count_present({rule.get('features')}) >= {rule.get('min_count', 1)}"
    if rtype == "percent_change":
        return (
            f"percent_change({rule.get('feature_t0')}->{rule.get('feature_t1')}) "
            f"{rule.get('op')} {rule.get('pct', rule.get('fraction'))}"
        )
    if rtype == "logical":
        op = str(rule.get("op", "and")).upper()
        subrules = rule.get("rules", []) or []
        parts = []
        for sr in subrules[:4]:
            if isinstance(sr, dict):
                parts.append(_format_rule(sr))
        suffix = " ..." if len(subrules) > 4 else ""
        return f"{op}(" + "; ".join(parts) + f"{suffix})"
    return json.dumps(rule)


def _print_score_card(
    score_spec: Dict[str, Any],
    test_metrics: Dict[str, Any],
    *,
    X_ref: pd.DataFrame | None = None,
) -> None:
    def _fmt(v: Any, nd: int = 3) -> str:
        if v is None:
            return "NA"
        try:
            return f"{float(v):.{nd}f}"
        except Exception:
            return str(v)

    rules = score_spec.get("rules", []) or []
    m = score_spec.get("metrics", {}) or {}
    threshold = int(m.get("optimal_threshold", 1))

    print("\n" + "=" * 64)
    print("AgentScore Final Score Card")
    print("=" * 64)
    print(f"Rules: {len(rules)}")
    print(f"Decision: positive if score >= {threshold}")
    print("-" * 64)
    print("RULES")
    print("-" * 64)
    for i, entry in enumerate(rules, start=1):
        rule = entry.get("rule", entry)
        print(f"{i:>2}. +1 if {_format_rule(rule, X_ref=X_ref)}")
    print("-" * 64)
    print("METRICS (TEST)")
    print("-" * 64)
    print(
        f"AUC: {_fmt(test_metrics.get('auc'))} | "
        f"AUPR: {_fmt(test_metrics.get('aupr'))} | "
        f"Brier: {_fmt(test_metrics.get('brier'))}"
    )
    print(
        f"Accuracy: {_fmt(test_metrics.get('accuracy'))} | "
        f"Precision: {_fmt(test_metrics.get('precision'))} | "
        f"Recall: {_fmt(test_metrics.get('recall'))} | "
        f"F1: {_fmt(test_metrics.get('f1'))}"
    )
    print("=" * 64)


def run_agentscore(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    *,
    config: AgentScoreConfig | None = None,
    chat_fn: ChatFn | None = None,
) -> Dict[str, Any]:
    """Run the core AgentScore method on user-provided train/test data.

    This function keeps the original feature-agent and scoring-agent algorithm logic
    exactly as in the original repository, with an optional chat-function override.
    """
    cfg = config or AgentScoreConfig()

    Xtr = _to_dataframe(X_train, name="X_train")
    Xte = _to_dataframe(X_test, name="X_test")
    ytr = _to_series(y_train, name="y_train")
    yte = _to_series(y_test, name="y_test")

    if len(Xtr) != len(ytr):
        raise ValueError("X_train and y_train length mismatch.")
    if len(Xte) != len(yte):
        raise ValueError("X_test and y_test length mismatch.")

    Xte = Xte.reindex(columns=Xtr.columns)

    X_agent_tr, y_agent_tr = Xtr, ytr
    X_agent_val, y_agent_val = None, None
    if len(ytr) >= 20 and ytr.nunique() >= 2:
        try:
            tr_idx, val_idx = train_test_split(
                np.arange(len(Xtr)),
                test_size=0.2,
                random_state=42,
                stratify=ytr,
            )
            X_agent_tr = Xtr.iloc[tr_idx]
            y_agent_tr = ytr.iloc[tr_idx]
            X_agent_val = Xtr.iloc[val_idx]
            y_agent_val = ytr.iloc[val_idx]
        except Exception:
            X_agent_tr, y_agent_tr = Xtr, ytr
            X_agent_val, y_agent_val = None, None

    tools = DatasetSummary(
        X_agent_tr,
        y_agent_tr,
        task_description=cfg.task_description,
        X_eval=X_agent_val,
        y_eval=y_agent_val,
    )

    reset_llm_usage_stats()
    with temporary_chat_function(chat_fn):
        # Import at call-time from split modules to avoid stale references to
        # pre-refactor langchain_agent module objects in long-lived notebooks.
        from .agents.feature_agent import run_feature_agent_langchain
        from .agents.scoring_agent import run_scoring_agent_langchain

        retained = run_feature_agent_langchain(
            tools,
            model_name=cfg.model_name,
            max_rules=cfg.feature_max_rules,
            iterations=cfg.feature_iterations,
            auc_threshold=cfg.feature_auc_threshold,
            verbose=cfg.verbose,
            temperature=cfg.temperature,
            validate_plausibility=cfg.validate_clinical_plausibility,
            discover_interactions=cfg.discover_interactions,
            enforce_diversity=cfg.enforce_diversity,
            score_diversification=cfg.score_diversification,
            diversify_jaccard_threshold=cfg.diversify_jaccard_threshold,
            diversify_min_pos_gain=cfg.diversify_min_pos_gain,
            proposal_tracking=cfg.proposal_tracking,
        )

        score_spec = run_scoring_agent_langchain(
            tools,
            retained,
            model_name=cfg.model_name,
            refine_steps=cfg.score_refine_steps,
            verbose=False,
            temperature=cfg.temperature,
            max_rules=cfg.feature_max_rules,
        )

    train_metrics = score_spec.get("metrics", {}) or {}
    optimal_k = int(train_metrics.get("optimal_threshold", 1))
    score_spec["optimal_threshold"] = optimal_k

    test_score_counts = apply_score_spec(Xte, score_spec, X_ref=Xtr)
    n_rules = len(score_spec.get("rules", []))
    test_probs = test_score_counts / max(n_rules, 1)
    test_preds = (test_score_counts >= float(optimal_k)).astype(int)

    test_metrics = eval_prob_metrics(yte, test_probs)
    test_metrics.update(
        {
            "accuracy": float(accuracy_score(yte, test_preds)),
            "precision": float(precision_score(yte, test_preds, zero_division=0)),
            "recall": float(recall_score(yte, test_preds, zero_division=0)),
            "f1": float(f1_score(yte, test_preds, zero_division=0)),
            "optimal_threshold": optimal_k,
        }
    )

    scores_df = pd.DataFrame(
        {
            "agent_score": test_score_counts,
            "agent_score_normalized": test_probs,
            "pred_label": test_preds,
            "y_true": yte.values,
        },
        index=Xte.index,
    )

    _print_score_card(score_spec, test_metrics, X_ref=Xtr)

    return {
        "config": asdict(cfg),
        "score_spec": score_spec,
        "retained_rules": retained,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "scores": scores_df,
        "n_rules": n_rules,
        "optimal_threshold": optimal_k,
        "debug_summary": tools.debug_summary() if hasattr(tools, "debug_summary") else None,
        "llm_usage_summary": get_llm_usage_stats(reset=False),
    }
