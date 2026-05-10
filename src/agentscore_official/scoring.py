from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

_TRUTHY_STRINGS = {"1", "true", "yes", "y", "t", "positive", "pos", "detected"}


def _is_numeric_series(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return True
    sn = pd.to_numeric(s, errors="coerce")
    return float(sn.notna().mean()) > 0.5


def _apply_rule_to_frame(X: pd.DataFrame, rule: Dict[str, Any], *, X_ref: pd.DataFrame | None = None) -> pd.Series:
    """Return binary Series indicating whether rule is satisfied per row.

    Copied from the original AgentScore CV implementation for score-application parity.
    """
    idx = X.index
    zeros = pd.Series(0, index=idx)
    if not rule:
        return zeros
    Xr = X_ref if (isinstance(X_ref, pd.DataFrame) and len(X_ref) > 0) else X
    rtype = rule.get("type")
    feat = rule.get("feature")
    if rtype == "numeric_threshold":
        if not feat or feat not in X.columns:
            return zeros
        s = X[feat]
        sn = pd.to_numeric(s, errors="coerce")
        med = sn.median()
        if pd.isna(med):
            med = 0.0
        sn = sn.fillna(med)
        thr = float(rule.get("threshold", 0))
        op = rule.get("op")
        if op == ">=":
            return (sn >= thr).astype(int)
        if op == ">":
            return (sn > thr).astype(int)
        if op == "<=":
            return (sn <= thr).astype(int)
        if op == "<":
            return (sn < thr).astype(int)
        return zeros
    if rtype == "numeric_range":
        if not feat or feat not in X.columns:
            return zeros
        s = X[feat]
        sn = pd.to_numeric(s, errors="coerce")
        low = float(rule.get("low", -np.inf))
        high = float(rule.get("high", np.inf))
        return ((sn >= low) & (sn <= high)).astype(int).fillna(0)
    if rtype == "missing_indicator":
        if not feat or feat not in X.columns:
            return zeros
        return X[feat].isna().astype(int)
    if rtype == "categorical_in":
        if not feat or feat not in X.columns:
            return zeros
        vals = set([str(v) for v in rule.get("in", [])])
        return X[feat].astype(str).isin(vals).astype(int)
    if rtype == "binary_true":
        if not feat or feat not in X.columns:
            return zeros
        s = X[feat]
        sn = pd.to_numeric(s, errors="coerce").astype(float)
        num_true = (sn > 0).fillna(False)
        str_true = s.astype(str).str.strip().str.lower().isin(_TRUTHY_STRINGS)
        return (num_true | str_true).astype(int)
    if rtype == "quantile_threshold":
        if not feat or feat not in X.columns or feat not in Xr.columns:
            return zeros
        q = float(rule.get("q", 0.5))
        op = rule.get("op")
        sr = pd.to_numeric(Xr[feat], errors="coerce")
        if sr.notna().sum() < 5:
            return zeros
        thr = float(sr.quantile(q))
        s = pd.to_numeric(X[feat], errors="coerce")
        if op == ">=":
            return (s >= thr).astype(int).fillna(0)
        if op == ">":
            return (s > thr).astype(int).fillna(0)
        if op == "<=":
            return (s <= thr).astype(int).fillna(0)
        if op == "<":
            return (s < thr).astype(int).fillna(0)
        return zeros
    if rtype == "zscore_threshold":
        if not feat or feat not in X.columns or feat not in Xr.columns:
            return zeros
        op = rule.get("op")
        zthr = float(rule.get("z"))
        sr = pd.to_numeric(Xr[feat], errors="coerce")
        mu = float(sr.mean()) if sr.notna().sum() else 0.0
        sd = float(sr.std()) if sr.notna().sum() >= 2 else 0.0
        denom = sd if sd > 1e-12 else 1e-12
        s = pd.to_numeric(X[feat], errors="coerce")
        z = (s - mu) / denom
        if op == ">=":
            return (z >= zthr).astype(int).fillna(0)
        if op == ">":
            return (z > zthr).astype(int).fillna(0)
        if op == "<=":
            return (z <= zthr).astype(int).fillna(0)
        if op == "<":
            return (z < zthr).astype(int).fillna(0)
        return zeros
    if rtype == "derived_numeric_threshold":
        expr = rule.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            return zeros
        try:
            from .agents.tools import _safe_eval_expr
        except Exception:
            return zeros
        try:
            series = _safe_eval_expr(expr, X)
        except Exception:
            return zeros
        op = rule.get("op")
        thr = float(rule.get("threshold"))
        if op == ">=":
            return (series >= thr).astype(int).fillna(0)
        if op == ">":
            return (series > thr).astype(int).fillna(0)
        if op == "<=":
            return (series <= thr).astype(int).fillna(0)
        if op == "<":
            return (series < thr).astype(int).fillna(0)
        return zeros
    if rtype == "count_present":
        feats = rule.get("features", [])
        if not isinstance(feats, list) or not feats:
            return zeros
        min_count = int(rule.get("min_count", 1))
        treat_nonzero = bool(rule.get("treat_nonzero_as_present", True))
        count = pd.Series(0, index=idx, dtype=int)
        for col in feats:
            if not isinstance(col, str) or col not in X.columns:
                continue
            s = X[col]
            if treat_nonzero and _is_numeric_series(s):
                sn = pd.to_numeric(s, errors="coerce").fillna(0)
                present = sn > 0
            else:
                present = s.astype(str).str.strip().str.lower().isin(_TRUTHY_STRINGS)
            count = count + present.astype(int)
        return (count >= min_count).astype(int).fillna(0)
    if rtype == "logical":
        op_name = str(rule.get("op", "and")).lower()
        subs = rule.get("rules", [])
        if not isinstance(subs, list) or not subs:
            return zeros
        masks = []
        for sr in subs:
            if not isinstance(sr, dict):
                continue
            masks.append(_apply_rule_to_frame(X, sr, X_ref=X_ref).astype(bool))
        if not masks:
            return zeros
        out = masks[0].copy()
        if op_name == "and":
            for m in masks[1:]:
                out = out & m
            return out.astype(int)
        if op_name == "or":
            for m in masks[1:]:
                out = out | m
            return out.astype(int)
        return zeros
    if rtype == "percent_change":
        col0 = rule.get("feature_t0") or rule.get("before")
        col1 = rule.get("feature_t1") or rule.get("after")
        if not isinstance(col0, str) or not isinstance(col1, str):
            return zeros
        if col0 not in X.columns or col1 not in X.columns:
            return zeros
        a = pd.to_numeric(X[col0], errors="coerce").astype(float)
        b = pd.to_numeric(X[col1], errors="coerce").astype(float)
        denom = a.abs()
        delta = pd.Series(np.nan, index=idx, dtype=float)
        nonzero = denom > 0
        delta.loc[nonzero] = (b.loc[nonzero] - a.loc[nonzero]) / denom.loc[nonzero]
        zero = ~nonzero
        if zero.any():
            bz = b.loc[zero]
            delta.loc[zero] = np.where(bz > 0, np.inf, np.where(bz < 0, -np.inf, 0.0))
        thr = rule.get("fraction")
        if thr is None:
            pct = rule.get("pct")
            if pct is None:
                return zeros
            thr = float(pct) / 100.0
        else:
            thr = float(thr)
        op = rule.get("op", ">=")
        direction = str(rule.get("direction", "increase")).lower()
        comp = delta if direction == "increase" else (-delta if direction == "decrease" else delta)
        if op == ">=":
            return (comp >= thr).astype(int).fillna(0)
        if op == ">":
            return (comp > thr).astype(int).fillna(0)
        if op == "<=":
            return (comp <= thr).astype(int).fillna(0)
        if op == "<":
            return (comp < thr).astype(int).fillna(0)
        return zeros
    return zeros


def apply_score_spec(X: pd.DataFrame, score_spec: Dict[str, Any], *, X_ref: pd.DataFrame | None = None) -> np.ndarray:
    """Apply score spec to dataframe and return raw counts per row."""
    score = np.zeros(len(X))
    rules = score_spec.get("rules", [])
    for entry in rules:
        rule = entry.get("rule", entry)
        z = _apply_rule_to_frame(X, rule, X_ref=X_ref)
        score += z.values
    return score


def eval_prob_metrics(y_true: pd.Series, probs: np.ndarray) -> Dict[str, Any]:
    y = pd.to_numeric(y_true, errors="coerce").fillna(0).astype(int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "auc": float(roc_auc_score(y, p)) if y.nunique() > 1 else None,
        "aupr": float(average_precision_score(y, p)) if y.nunique() > 1 else None,
        "brier": float(brier_score_loss(y, p)),
    }
