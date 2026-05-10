from __future__ import annotations

import json
import difflib
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
import ast
import operator as op


def is_numeric_series(s: pd.Series) -> bool:
    # Consider numeric if dtype is numeric or if >50% values convert to numbers
    if pd.api.types.is_numeric_dtype(s):
        return True
    sn = pd.to_numeric(s, errors="coerce")
    return float(sn.notna().mean()) > 0.5


# ---- Safe expression evaluation for derived features ----
_ALLOWED_BINOPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
}
_ALLOWED_UNARY = {ast.UAdd: lambda x: x, ast.USub: op.neg}
_ALLOWED_FUNCS = {
    "abs": np.abs,
    "log": np.log,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "clip": np.clip,
}


def _safe_eval_expr(expr: str, X: pd.DataFrame) -> pd.Series:
    """Safely evaluate a vectorized arithmetic expression using columns in X.

    Allowed tokens: column names present in X, numbers, parentheses, + - * / ** %,
    and functions in _ALLOWED_FUNCS. Returns a Series aligned to X.index.
    """
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError("Only numeric constants allowed in expressions")
        # For Python < 3.8: ast.Num was used for numeric literals (now handled by ast.Constant)
        # Check node type name to avoid importing deprecated ast.Num
        if type(node).__name__ == 'Num' and hasattr(node, 'n'):
            return float(node.n)
        if isinstance(node, ast.Name):
            name = node.id
            if name not in X.columns:
                raise ValueError(f"Unknown variable '{name}' in expression")
            return pd.to_numeric(X[name], errors="coerce").astype(float)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only simple function names are allowed")
            fname = node.func.id
            fn = _ALLOWED_FUNCS.get(fname)
            if fn is None:
                raise ValueError(f"Function '{fname}' not permitted")
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords}
            return fn(*args, **kwargs)
        raise ValueError("Unsupported expression construct")

    out = _eval(tree)
    # Ensure Series alignment
    if isinstance(out, (int, float)):
        out = pd.Series(out, index=X.index, dtype=float)
    elif isinstance(out, np.ndarray):
        out = pd.Series(out, index=X.index)
    return pd.to_numeric(out, errors="coerce")


_TRUTHY_STRINGS: Set[str] = {"1", "true", "yes", "y", "t", "positive", "pos", "detected"}


@dataclass
class DatasetSummary:
    X: pd.DataFrame
    y: pd.Series
    task_description: str = ""
    X_eval: Optional[pd.DataFrame] = None
    y_eval: Optional[pd.Series] = None

    def __post_init__(self):
        # Align indices
        self.X = self.X.copy()
        self.y = self.y.loc[self.X.index]
        if self.X_eval is not None and self.y_eval is not None:
            self.X_eval = self.X_eval.copy()
            self.y_eval = self.y_eval.loc[self.X_eval.index]
        # Precompute numeric coercions and simple stats caches to avoid recomputation per rule
        self._X_num = self.X.apply(pd.to_numeric, errors="coerce")
        self._mean_cache: Dict[str, float] = {}
        self._std_cache: Dict[str, float] = {}
        self._quant_cache: Dict[str, Dict[float, float]] = {}
        self._rule_cache: Dict[str, pd.Series] = {}
        self._rule_cache_cap = 512
        # Debug instrumentation (no raw data stored).
        self._debug_events: List[Dict[str, Any]] = []
        self._debug_cap = 2000
        self._semantic_profile_cache: Optional[Dict[str, Any]] = None

    def semantic_profile(self) -> Dict[str, Any]:
        """Summarize feature-name 'semantic richness' (string-only; no data exposure)."""
        if self._semantic_profile_cache is not None:
            return self._semantic_profile_cache
        cols = [str(c) for c in self.X.columns]
        lens = np.asarray([len(c) for c in cols], dtype=float) if cols else np.asarray([], dtype=float)
        def _frac(pred) -> float:
            if not cols:
                return 0.0
            return float(sum(1 for c in cols if pred(c)) / len(cols))

        profile = {
            "n_features": int(len(cols)),
            "mean_name_len": float(lens.mean()) if lens.size else 0.0,
            "p95_name_len": float(np.percentile(lens, 95)) if lens.size else 0.0,
            "max_name_len": float(lens.max()) if lens.size else 0.0,
            "frac_with_space": _frac(lambda s: " " in s),
            "frac_with_parens": _frac(lambda s: "(" in s or ")" in s),
            "frac_with_comma": _frac(lambda s: "," in s),
            "frac_with_double_underscore": _frac(lambda s: "__" in s),
            "frac_with_slash": _frac(lambda s: "/" in s),
        }
        self._semantic_profile_cache = profile
        return profile

    def log_event(self, kind: str, **fields: Any) -> None:
        """Record a small debug event. Intended for analyzing rejection/bias patterns."""
        if not isinstance(kind, str) or not kind:
            return

        def _sanitize(v: Any) -> Any:
            if v is None or isinstance(v, (int, float, bool)):
                return v
            if isinstance(v, str):
                s = v.replace("\n", " ").strip()
                return s[:240]
            if isinstance(v, (list, tuple, set)):
                out = []
                for it in list(v)[:20]:
                    out.append(_sanitize(it))
                return out
            if isinstance(v, dict):
                out = {}
                for k, vv in list(v.items())[:30]:
                    out[str(k)[:80]] = _sanitize(vv)
                return out
            return str(v)[:240]

        evt = {"kind": kind}
        for k, v in fields.items():
            evt[str(k)[:80]] = _sanitize(v)
        if len(self._debug_events) >= int(self._debug_cap):
            # Keep the tail; early events are usually less informative.
            self._debug_events = self._debug_events[-int(self._debug_cap // 2):]
        self._debug_events.append(evt)

    def debug_summary(self) -> Dict[str, Any]:
        """Aggregate debug events into compact counts for artifacts."""
        counts: Dict[str, int] = {}
        by_reason: Dict[str, int] = {}
        by_kind: Dict[str, int] = {}
        for e in self._debug_events:
            k = str(e.get("kind", "unknown"))
            by_kind[k] = int(by_kind.get(k, 0)) + 1
            if k == "proposal_reject":
                r = str(e.get("reason", "unknown"))
                by_reason[r] = int(by_reason.get(r, 0)) + 1
        # Helpful rollups
        counts["n_events"] = int(len(self._debug_events))
        counts["n_reject"] = int(by_kind.get("proposal_reject", 0))
        counts["n_accept"] = int(by_kind.get("proposal_accept", 0))
        counts["n_parsed"] = int(by_kind.get("proposal_parsed", 0))
        return {
            "semantic_profile": self.semantic_profile(),
            "counts": counts,
            "by_kind": dict(sorted(by_kind.items(), key=lambda kv: (-kv[1], kv[0]))),
            "by_reason": dict(sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    # ===== Agent helper tools (no raw data exposure) =====

    def baseline_feature_shortlist(
        self,
        *,
        top_k: int = 20,
        max_rows: int = 5000,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Return a shortlist of predictive features from classical baselines.

        This is intended to guide the LLM toward reliable variable names and strong signals.
        """
        out: Dict[str, Any] = {"top_k": int(top_k), "methods": {}}
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.exceptions import ConvergenceWarning
        except Exception as e:
            return {"error": f"sklearn_unavailable: {type(e).__name__}"}

        if self.y.nunique() < 2 or len(self.X) < 20:
            return {"error": "insufficient data/classes"}

        Xn = self._X_num.copy()
        # Simple imputation; stay consistent with other tooling.
        try:
            med = Xn.median(numeric_only=True)
            Xn = Xn.fillna(med)
        except Exception:
            Xn = Xn.fillna(0)

        y01 = pd.to_numeric(self.y, errors="coerce").fillna(0).astype(int)

        # Optional downsample to keep this tool fast.
        if len(Xn) > int(max_rows):
            try:
                pos_idx = y01[y01 == 1].index
                neg_idx = y01[y01 == 0].index
                per = max_rows // 2
                keep = []
                if len(pos_idx) > 0:
                    keep += pos_idx.to_series().sample(n=min(per, len(pos_idx)), random_state=random_state).tolist()
                if len(neg_idx) > 0:
                    keep += neg_idx.to_series().sample(n=min(per, len(neg_idx)), random_state=random_state).tolist()
                if keep:
                    Xn = Xn.loc[keep]
                    y01 = y01.loc[keep]
            except Exception:
                pass

        # Logistic (L1) shortlist.
        try:
            lr = LogisticRegression(
                penalty="l1",
                solver="saga",
                max_iter=2000,
                C=0.2,
                random_state=random_state,
            )
            # sklearn>=1.8 emits deprecation/no-op warnings here; suppress to keep agent logs clean.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model._logistic")
                warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.linear_model._logistic")
                warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn.linear_model._sag")
                lr.fit(Xn.values, y01.values)
            coefs = np.asarray(lr.coef_).reshape(-1)
            idx = np.argsort(np.abs(coefs))[::-1][: int(top_k)]
            feats = [str(Xn.columns[i]) for i in idx if i < len(Xn.columns) and abs(float(coefs[i])) > 0]
            out["methods"]["logistic_l1"] = feats[: int(top_k)]
        except Exception as e:
            out["methods"]["logistic_l1"] = {"error": f"{type(e).__name__}: {e}"}

        # Decision tree shortlist.
        try:
            dt = DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=25,
                random_state=random_state,
            )
            dt.fit(Xn.values, y01.values)
            imp = np.asarray(getattr(dt, "feature_importances_", np.zeros(Xn.shape[1])))
            idx = np.argsort(imp)[::-1][: int(top_k)]
            feats = [str(Xn.columns[i]) for i in idx if i < len(Xn.columns) and float(imp[i]) > 0]
            out["methods"]["decision_tree"] = feats[: int(top_k)]
        except Exception as e:
            out["methods"]["decision_tree"] = {"error": f"{type(e).__name__}: {e}"}

        return out

    def fasterrisk_suggested_features(
        self,
        *,
        max_rules: int = 8,
        max_coefficient: int = 3,
    ) -> Dict[str, Any]:
        """Use FasterRisk to identify the most predictive features and their directions.

        This tool runs FasterRisk optimization to find the most important features
        for prediction. It returns which features matter most and whether higher or
        lower values indicate higher risk. The agent should then find appropriate
        ROUND NUMBER thresholds for these features.

        Returns a dict with:
        - 'features': List of feature suggestions with direction and stats
        - 'priority_order': Features ranked by importance (absolute weight)
        
        NOTE: This provides feature SUGGESTIONS only. The agent must still:
        1. Find clinically meaningful round-number thresholds
        2. Validate rules with the scoring tools
        3. Consider feature combinations for complex rules
        """
        out: Dict[str, Any] = {"max_rules": int(max_rules), "available": False}

        try:
            from fasterrisk.wrapper import FasterRisk
        except Exception as e:
            out["error"] = f"FasterRisk not available: {type(e).__name__}"
            return out

        if self.y.nunique() < 2 or len(self.X) < 50:
            out["error"] = "insufficient data/classes"
            return out

        Xn = self._X_num.copy()
        try:
            med = Xn.median(numeric_only=True)
            Xn = Xn.fillna(med)
        except Exception:
            Xn = Xn.fillna(0)

        y01 = pd.to_numeric(self.y, errors="coerce").fillna(0).astype(int)

        # Convert to +1/-1 for FasterRisk
        try:
            y_pm1 = np.where(y01.values == 1, 1, -1)
        except Exception as e:
            out["error"] = f"label conversion failed: {e}"
            return out

        # Standardize features
        mean = Xn.mean(numeric_only=True)
        std = Xn.std(numeric_only=True).replace(0, 1.0)
        Xz = (Xn - mean) / std

        try:
            # Fit FasterRisk with sparsity constraint
            model = FasterRisk(k=int(max_rules), lb=-int(max_coefficient), ub=int(max_coefficient))
            model.fit(Xz.values, y_pm1)
            multipliers, beta0s, betas = model.get_model_params()

            # Take the best solution
            coefficients = np.asarray(betas)[0].astype(float).ravel()

            # Find non-zero coefficients and their features
            feature_names = list(Xn.columns)
            features = []

            for i, coef in enumerate(coefficients):
                if abs(coef) < 0.5:  # Skip near-zero coefficients
                    continue

                feat = str(feature_names[i])
                weight = int(round(coef))

                # Get feature statistics to help the agent find round thresholds
                vals = pd.to_numeric(self.X[feat], errors="coerce").dropna()
                if len(vals) < 5:
                    continue

                # Calculate percentiles to show the feature range
                p5 = float(vals.quantile(0.05))
                p25 = float(vals.quantile(0.25))
                p50 = float(vals.quantile(0.50))
                p75 = float(vals.quantile(0.75))
                p95 = float(vals.quantile(0.95))

                # Determine direction
                if weight > 0:
                    direction = "higher_is_riskier"
                    suggested_region = "upper"  # Look for thresholds in upper range
                    search_hint = f"Try thresholds between {p50:.1f} and {p95:.1f}"
                else:
                    direction = "lower_is_riskier"
                    suggested_region = "lower"  # Look for thresholds in lower range
                    search_hint = f"Try thresholds between {p5:.1f} and {p50:.1f}"

                features.append({
                    "feature": feat,
                    "direction": direction,
                    "importance": abs(weight),  # Higher = more important
                    "suggested_region": suggested_region,
                    "search_hint": search_hint,
                    "stats": {
                        "p5": round(p5, 2),
                        "p25": round(p25, 2),
                        "median": round(p50, 2),
                        "p75": round(p75, 2),
                        "p95": round(p95, 2),
                    },
                })

            # Sort by importance
            features.sort(key=lambda x: x["importance"], reverse=True)
            priority_order = [f["feature"] for f in features]

            out["available"] = True
            out["features"] = features
            out["priority_order"] = priority_order
            out["n_suggested"] = len(features)
            out["note"] = (
                "These are the most predictive features identified by FasterRisk. "
                "Use these as starting points, but find ROUND NUMBER thresholds "
                "(e.g., age > 65, not age > 67.3). Check the 'stats' and 'search_hint' "
                "for guidance on where to look for good threshold values."
            )

        except Exception as e:
            out["error"] = f"FasterRisk optimization failed: {type(e).__name__}: {e}"

        return out

    def validate_and_sanitize_rule(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        """Validate schema and (when safe) fix feature name mismatches.

        Returns: {"ok": bool, "rule": <sanitized_rule>, "reason": <string>, "suggestions": [..]}.
        """
        if not isinstance(rule, dict):
            return {"ok": False, "reason": "not_a_dict", "suggestions": []}
        rtype = rule.get("type")
        if not isinstance(rtype, str) or not rtype:
            return {"ok": False, "reason": "missing_type", "suggestions": []}

        columns = [str(c) for c in self.X.columns]
        col_set = set(columns)
        lower_map: Dict[str, str] = {}
        for c in columns:
            k = c.strip().lower()
            # Only accept unambiguous mappings.
            if k in lower_map and lower_map[k] != c:
                lower_map[k] = ""  # ambiguous
            else:
                lower_map[k] = c

        def _closest(name: str) -> Tuple[Optional[str], List[str]]:
            if not name or not columns:
                return None, []
            k = name.strip().lower()
            if k in lower_map and lower_map[k]:
                return lower_map[k], [lower_map[k]]
            matches = difflib.get_close_matches(name, columns, n=5, cutoff=0.86)
            best = matches[0] if matches else None
            return best, matches

        def _fix_feature_key(obj: Dict[str, Any], key: str) -> Tuple[bool, List[str]]:
            v = obj.get(key)
            if not isinstance(v, str) or not v:
                return True, []
            if v in col_set:
                return True, []
            best, matches = _closest(v)
            if best is not None:
                obj[key] = best
                return True, matches
            return False, matches

        def _fix_feature_list(obj: Dict[str, Any], key: str) -> Tuple[bool, List[str]]:
            feats = obj.get(key)
            if feats is None:
                return True, []
            if not isinstance(feats, list) or not feats:
                return False, []
            all_matches: List[str] = []
            fixed = []
            ok = True
            for f in feats:
                if not isinstance(f, str):
                    ok = False
                    continue
                if f in col_set:
                    fixed.append(f)
                    continue
                best, matches = _closest(f)
                all_matches.extend(matches)
                if best is None:
                    ok = False
                else:
                    fixed.append(best)
            obj[key] = fixed
            return ok, all_matches[:10]

        sanitized = dict(rule)
        suggestions: List[str] = []

        # Basic per-type checks + safe repairs.
        if rtype in {"numeric_threshold", "numeric_range", "missing_indicator", "categorical_in", "binary_true", "quantile_threshold"}:
            ok, sugg = _fix_feature_key(sanitized, "feature")
            suggestions.extend(sugg)
            if not ok:
                return {"ok": False, "reason": "unknown_feature", "suggestions": suggestions}
        elif rtype == "count_present":
            ok, sugg = _fix_feature_list(sanitized, "features")
            suggestions.extend(sugg)
            if not ok:
                return {"ok": False, "reason": "unknown_feature", "suggestions": suggestions}
        elif rtype == "percent_change":
            ok0, s0 = _fix_feature_key(sanitized, "feature_t0")
            ok1, s1 = _fix_feature_key(sanitized, "feature_t1")
            suggestions.extend(s0 + s1)
            if not (ok0 and ok1):
                return {"ok": False, "reason": "unknown_feature", "suggestions": suggestions}
        elif rtype == "logical":
            subs = sanitized.get("rules")
            if not isinstance(subs, list) or not subs:
                return {"ok": False, "reason": "missing_subrules", "suggestions": []}
            fixed_subs = []
            for sr in subs:
                if not isinstance(sr, dict):
                    continue
                rr = self.validate_and_sanitize_rule(sr)
                if not rr.get("ok"):
                    return {"ok": False, "reason": f"logical_subrule_{rr.get('reason')}", "suggestions": rr.get("suggestions", [])}
                fixed_subs.append(rr["rule"])
            sanitized["rules"] = fixed_subs
        elif rtype == "derived_numeric_threshold":
            expr = sanitized.get("expr")
            if not isinstance(expr, str) or not expr.strip():
                return {"ok": False, "reason": "missing_expr", "suggestions": []}
            # Try to map unknown variable tokens in the expression using close matches.
            try:
                tree = ast.parse(expr, mode="eval")
                names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
            except Exception:
                names = []
            expr_fixed = expr
            for name in names:
                if name in col_set:
                    continue
                best, matches = _closest(name)
                suggestions.extend(matches)
                if best is None:
                    return {"ok": False, "reason": "unknown_feature", "suggestions": suggestions[:10]}
                # Replace token occurrences (word boundary).
                expr_fixed = re.sub(rf"\\b{re.escape(name)}\\b", best, expr_fixed)
            sanitized["expr"] = expr_fixed
        else:
            return {"ok": False, "reason": "unsupported_type", "suggestions": []}

        return {"ok": True, "rule": sanitized, "reason": "ok", "suggestions": suggestions[:10]}

    def marginal_positive_gain(
        self,
        rule: Dict[str, Any],
        *,
        retained_rules: List[Dict[str, Any]] | None = None,
        use_eval: bool = True,
    ) -> Dict[str, Any]:
        """Compute marginal positive coverage gain vs a retained set (positives-only)."""
        retained_rules = retained_rules or []
        y = self.y_eval if (use_eval and self.y_eval is not None) else self.y
        if y is None or y.nunique() < 2:
            return {"gain": None}
        y01 = pd.to_numeric(y, errors="coerce").fillna(0).astype(int).values
        pos = (y01 == 1)
        pos_total = int(pos.sum())
        if pos_total <= 0:
            return {"gain": None, "pos_total": 0}
        try:
            cand = self.rule_mask(rule, use_eval=use_eval).astype(bool)
        except Exception:
            return {"gain": None}
        cand_pos = np.logical_and(cand, pos)
        union = np.zeros_like(cand_pos, dtype=bool)
        for it in retained_rules:
            rr = it.get("rule", it) if isinstance(it, dict) else it
            if not isinstance(rr, dict):
                continue
            try:
                m = self.rule_mask(rr, use_eval=use_eval).astype(bool)
            except Exception:
                continue
            union = np.logical_or(union, np.logical_and(m, pos))
        new_pos = int(np.logical_and(cand_pos, np.logical_not(union)).sum())
        return {"gain": float(new_pos / max(pos_total, 1)), "new_pos": int(new_pos), "pos_total": int(pos_total)}

    def best_rule_templates(
        self,
        *,
        top_k_features: int = 10,
        per_feature: int = 1,
        use_eval: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return top rule templates (with AUC/coverage) to guide the LLM."""
        feats = [r.get("feature") for r in (self.get_feature_importance_univariate(top_k=top_k_features) or [])]
        out: List[Dict[str, Any]] = []
        for feat in feats:
            if not isinstance(feat, str) or feat not in self.X.columns:
                continue
            for _ in range(max(1, int(per_feature))):
                best = self.get_optimal_threshold(feat, n_candidates=12)
                if not isinstance(best, dict) or best.get("error"):
                    continue
                rule = {
                    "type": "numeric_threshold",
                    "feature": feat,
                    "op": best.get("best_op"),
                    "threshold": float(best.get("best_threshold")),
                }
                m = self.evaluate_rule_auc(rule)
                cov = self.evaluate_rule_coverage(rule, use_eval=use_eval)
                out.append(
                    {
                        "rule": rule,
                        "auc": m.get("auc"),
                        "coverage": {
                            "pos": cov.get("pos_coverage"),
                            "neg": cov.get("neg_coverage"),
                            "prevalence": cov.get("prevalence"),
                        },
                    }
                )
        # Sort by AUC desc
        out.sort(key=lambda d: float(d.get("auc") or 0.0), reverse=True)
        return out[: int(top_k_features)]

    def interaction_rule_templates(
        self,
        *,
        top_k_features: int = 12,
        max_pairs: int = 25,
        min_lift: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Suggest interaction (logical AND) rules ranked by incremental AUC lift."""
        uni = self.get_feature_importance_univariate(top_k=top_k_features)
        feats = [r.get("feature") for r in uni if isinstance(r, dict) and isinstance(r.get("feature"), str)]
        if len(feats) < 2:
            return []
        # Precompute best single-threshold rules for each feature.
        best_single: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        for f in feats:
            best = self.get_optimal_threshold(f, n_candidates=10)
            if not isinstance(best, dict) or best.get("error"):
                continue
            r = {"type": "numeric_threshold", "feature": f, "op": best.get("best_op"), "threshold": float(best.get("best_threshold"))}
            m = self.evaluate_rule_auc(r)
            if m.get("auc") is None:
                continue
            best_single[f] = (float(m["auc"]), r)
        out = []
        pairs = 0
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                if pairs >= int(max_pairs):
                    break
                f1, f2 = feats[i], feats[j]
                if f1 not in best_single or f2 not in best_single:
                    continue
                auc1, r1 = best_single[f1]
                auc2, r2 = best_single[f2]
                inter = {"type": "logical", "op": "and", "rules": [r1, r2]}
                m = self.evaluate_rule_auc(inter)
                auc = m.get("auc")
                if auc is None:
                    continue
                lift = float(auc) - max(float(auc1), float(auc2))
                if lift < float(min_lift):
                    continue
                out.append({"rule": inter, "auc": float(auc), "lift": float(lift), "features": [f1, f2]})
                pairs += 1
            if pairs >= int(max_pairs):
                break
        out.sort(key=lambda d: (float(d.get("lift") or 0.0), float(d.get("auc") or 0.0)), reverse=True)
        return out[: min(int(max_pairs), 10)]

    def derived_rule_templates(self, *, top_k: int = 10) -> List[Dict[str, Any]]:
        """Return derived-feature rules with learned thresholds."""
        derived = self.suggest_derived_features(top_k=max(10, int(top_k)))
        out = []
        for d in derived:
            expr = d.get("expression")
            if not isinstance(expr, str) or not expr.strip():
                continue
            try:
                series = _safe_eval_expr(expr, self.X)
            except Exception:
                continue
            sn = pd.to_numeric(series, errors="coerce")
            if sn.notna().sum() < 20 or sn.nunique() < 2 or self.y.nunique() < 2:
                continue
            # Candidate thresholds at percentiles.
            percentiles = np.linspace(10, 90, 12)
            thr_list = []
            try:
                thr_list = [float(np.nanpercentile(sn.dropna(), p)) for p in percentiles]
            except Exception:
                continue
            best_auc = -1.0
            best_rule = None
            for thr in thr_list:
                for op_ in (">=", "<"):
                    rule = {"type": "derived_numeric_threshold", "expr": expr, "op": op_, "threshold": float(thr)}
                    m = self.evaluate_rule_auc(rule)
                    auc = m.get("auc")
                    if auc is None:
                        continue
                    if float(auc) > best_auc:
                        best_auc = float(auc)
                        best_rule = rule
            if best_rule is None:
                continue
            out.append({"rule": best_rule, "auc": float(best_auc), "expression": expr})
        out.sort(key=lambda d: float(d.get("auc") or 0.0), reverse=True)
        return out[: int(top_k)]

    def evaluate_score_metrics(self, score_spec: Dict[str, Any], *, objective: str = "youden") -> Dict[str, Any]:
        """Evaluate a score spec (AUC + threshold objective + calibration).

        `objective` selects the classification threshold K:
          - `youden` (default): maximize sens + spec - 1
          - `f1`: maximize F1 score
          - `balanced_accuracy`: maximize (sens + spec)/2
        """
        rules = score_spec.get("rules", [])
        if not rules:
            return {"auc": None, "note": "no rules"}

        def _score_on(X: pd.DataFrame) -> np.ndarray:
            score = np.zeros(len(X))
            for r in rules:
                rule = r.get("rule") if isinstance(r, dict) else r
                z = self._apply_rule_to_frame(rule, X, allow_cache=(X is self.X))
                score = score + z.values
            return score

        score_tr = _score_on(self.X)
        if self.y.nunique() < 2:
            return {"auc": None}

        n_rules = int(len(rules))
        probs_tr = np.clip(score_tr / max(n_rules, 1), 1e-6, 1 - 1e-6)
        auc_tr = float(roc_auc_score(self.y, probs_tr))
        brier_tr = float(brier_score_loss(self.y, probs_tr))

        def _ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
            bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
            ece = 0.0
            for i in range(len(bins) - 1):
                lo, hi = bins[i], bins[i + 1]
                mask = (p >= lo) & (p < hi) if i < len(bins) - 2 else (p >= lo) & (p <= hi)
                n = int(mask.sum())
                if n <= 0:
                    continue
                acc = float(y_true[mask].mean())
                conf = float(p[mask].mean())
                ece += (n / max(len(p), 1)) * abs(acc - conf)
            return float(ece)

        y01_tr = pd.to_numeric(self.y, errors="coerce").fillna(0).astype(int).values
        ece_tr = _ece(y01_tr, probs_tr, n_bins=10)

        # Threshold sweep
        best_k = 1
        best_obj = -1e9
        best_youden = -1e9
        threshold_results = []
        for k in range(1, n_rules + 1):
            pred = (score_tr >= k).astype(int)
            tp = int(((pred == 1) & (y01_tr == 1)).sum())
            tn = int(((pred == 0) & (y01_tr == 0)).sum())
            fp = int(((pred == 1) & (y01_tr == 0)).sum())
            fn = int(((pred == 0) & (y01_tr == 1)).sum())
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            youden = sens + spec - 1.0
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * ppv * sens / (ppv + sens)) if (ppv + sens) > 0 else 0.0
            bal_acc = 0.5 * (sens + spec)
            threshold_results.append(
                {
                    "k": int(k),
                    "sens": round(float(sens), 3),
                    "spec": round(float(spec), 3),
                    "ppv": round(float(ppv), 3),
                    "f1": round(float(f1), 3),
                    "youden_j": round(float(youden), 3),
                    "balanced_accuracy": round(float(bal_acc), 3),
                }
            )
            if youden > best_youden:
                best_youden = youden
            obj = youden
            if str(objective).lower() == "f1":
                obj = f1
            elif str(objective).lower() in {"balanced_accuracy", "balanced"}:
                obj = bal_acc
            if obj > best_obj:
                best_obj = obj
                best_k = int(k)

        # Eval split if present
        auc_ev = None
        brier_ev = None
        ece_ev = None
        if self.X_eval is not None and self.y_eval is not None and self.y_eval.nunique() >= 2:
            score_ev = _score_on(self.X_eval)
            probs_ev = np.clip(score_ev / max(n_rules, 1), 1e-6, 1 - 1e-6)
            try:
                auc_ev = float(roc_auc_score(self.y_eval, probs_ev))
            except Exception:
                auc_ev = None
            try:
                brier_ev = float(brier_score_loss(self.y_eval, probs_ev))
            except Exception:
                brier_ev = None
            try:
                y01_ev = pd.to_numeric(self.y_eval, errors="coerce").fillna(0).astype(int).values
                ece_ev = _ece(y01_ev, probs_ev, n_bins=10)
            except Exception:
                ece_ev = None

        # Compute final metrics at chosen threshold (train)
        pred_opt = (score_tr >= best_k).astype(int)
        tp = int(((pred_opt == 1) & (y01_tr == 1)).sum())
        tn = int(((pred_opt == 0) & (y01_tr == 0)).sum())
        fp = int(((pred_opt == 1) & (y01_tr == 0)).sum())
        fn = int(((pred_opt == 0) & (y01_tr == 1)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

        return {
            "auc": float(auc_ev) if auc_ev is not None else float(auc_tr),
            "auc_train": float(auc_tr),
            "auc_eval": float(auc_ev) if auc_ev is not None else None,
            "brier_train": float(brier_tr),
            "brier_eval": float(brier_ev) if brier_ev is not None else None,
            "ece_train": float(ece_tr),
            "ece_eval": float(ece_ev) if ece_ev is not None else None,
            "n_rules": n_rules,
            "objective": str(objective),
            "optimal_threshold": int(best_k),
            "sensitivity": round(float(sens), 3),
            "specificity": round(float(spec), 3),
            "ppv": round(float(ppv), 3),
            "npv": round(float(npv), 3),
            "threshold_analysis": threshold_results,
        }

    def _num_col(self, name: str) -> pd.Series:
        if name in self._X_num.columns:
            return self._X_num[name]
        return pd.to_numeric(self.X[name], errors="coerce")

    def _num_col_from(self, X: pd.DataFrame, name: str) -> pd.Series:
        if X is self.X:
            return self._num_col(name)
        return pd.to_numeric(X[name], errors="coerce")

    def _get_mean_std(self, name: str) -> Tuple[float, float]:
        if name not in self._mean_cache:
            s = self._num_col(name)
            self._mean_cache[name] = float(s.mean())
        if name not in self._std_cache:
            s = self._num_col(name)
            self._std_cache[name] = float(s.std()) if s.notna().sum() >= 2 else 0.0
        return self._mean_cache[name], self._std_cache[name]

    def _get_quantile(self, name: str, q: float) -> float:
        # Round q to 2 decimals to control cache size
        q2 = float(round(min(max(q, 0.0), 1.0), 2))
        if name not in self._quant_cache:
            self._quant_cache[name] = {}
        if q2 not in self._quant_cache[name]:
            s = self._num_col(name)
            self._quant_cache[name][q2] = float(s.quantile(q2)) if s.notna().any() else 0.0
        return self._quant_cache[name][q2]

    def _cache_rule(self, key: str, z: pd.Series) -> pd.Series:
        if len(self._rule_cache) >= self._rule_cache_cap:
            # drop arbitrary 10 items to free space
            for _ in range(10):
                try:
                    self._rule_cache.pop(next(iter(self._rule_cache)))
                except Exception:
                    break
        self._rule_cache[key] = z
        return z

    def list_variables(self) -> List[Dict[str, Any]]:
        out = []
        for c in self.X.columns:
            s = self.X[c]
            typ = "numeric" if is_numeric_series(s) else "categorical"
            out.append({"name": c, "type": typ})
        return out

    def get_variable_summary(self, name: str) -> Dict[str, Any]:
        s = self.X[name]
        y = self.y
        if is_numeric_series(pd.to_numeric(s, errors="coerce")):
            sn = pd.to_numeric(s, errors="coerce")
            # Guard against all-NaN or too-few values to avoid numpy warnings
            nn = int(sn.notna().sum())
            mean_v = float(sn.mean()) if nn >= 1 else float("nan")
            std_v = float(sn.std()) if nn >= 2 else 0.0
            med_v = float(sn.median()) if nn >= 1 else float("nan")
            overall = {
                "mean": mean_v,
                "std": std_v,
                "median": med_v,
                "missing_frac": float(sn.isna().mean()),
            }
            by_class = {}
            for cls in sorted(y.dropna().unique()):
                mask = y == cls
                vals = sn[mask]
                nvc = int(vals.notna().sum())
                mean_c = float(vals.mean()) if nvc >= 1 else float("nan")
                std_c = float(vals.std()) if nvc >= 2 else 0.0
                med_c = float(vals.median()) if nvc >= 1 else float("nan")
                by_class[int(cls)] = {
                    "mean": mean_c,
                    "std": std_c,
                    "median": med_c,
                    "n": nvc,
                }
            return {"name": name, "type": "numeric", "overall": overall, "by_class": by_class}
        else:
            sc = s.astype("category")
            cats = list(sc.cat.categories)
            overall_counts = sc.value_counts(dropna=False).to_dict()
            overall = {str(k): int(v) for k, v in overall_counts.items()}
            by_class = {}
            for cls in sorted(y.dropna().unique()):
                mask = y == cls
                counts = sc[mask].value_counts(dropna=False).to_dict()
                by_class[int(cls)] = {str(k): int(v) for k, v in counts.items()}
            return {"name": name, "type": "categorical", "categories": cats, "overall": overall, "by_class": by_class}

    # ----- Rule evaluation (returns metrics only; no data exposure) -----
    def _apply_rule_to_frame(self, rule: Dict[str, Any], X: pd.DataFrame, *, allow_cache: bool) -> pd.Series:
        cache_key = None
        if allow_cache:
            # Lightweight memoization by rule JSON (only safe for self.X index)
            try:
                cache_key = json.dumps(rule, sort_keys=True)
                if cache_key in self._rule_cache:
                    return self._rule_cache[cache_key]
            except Exception:
                cache_key = None

        rtype = rule.get("type")
        feat = rule.get("feature")
        idx = X.index
        # Some rule types won't use a single 'feature'
        s = X[feat] if isinstance(feat, str) and feat in X.columns else None
        if rtype == "numeric_threshold":
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            s = self._num_col_from(X, feat)
            op = rule.get("op")  # one of ">=", ">", "<=", "<"
            thr = float(rule.get("threshold"))
            if op == ">=":
                z = (s >= thr).astype(int).fillna(0)
            elif op == ">":
                z = (s > thr).astype(int).fillna(0)
            elif op == "<=":
                z = (s <= thr).astype(int).fillna(0)
            elif op == "<":
                z = (s < thr).astype(int).fillna(0)
            else:
                raise ValueError("Invalid op for numeric_threshold")
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "numeric_range":
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            sn = self._num_col_from(X, feat)
            low = rule.get("low")
            high = rule.get("high")
            if low is None or high is None:
                raise ValueError("numeric_range requires 'low' and 'high'")
            low = float(low); high = float(high)
            z = ((sn >= low) & (sn <= high)).astype(int).fillna(0)
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "missing_indicator":
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            z = s.isna().astype(int)
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "categorical_in":
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            vals = set([str(v) for v in rule.get("in", [])])
            z = s.astype(str).isin(vals).astype(int)
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "binary_true":
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            sn = self._num_col_from(X, feat)
            num_true = (sn > 0).fillna(False)
            str_true = s.astype(str).str.strip().str.lower().isin(_TRUTHY_STRINGS)
            z = (num_true | str_true).astype(int)
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "derived_numeric_threshold":
            expr = rule.get("expr")
            if not isinstance(expr, str) or not expr.strip():
                raise ValueError("derived_numeric_threshold requires non-empty 'expr'")
            series = _safe_eval_expr(expr, X)
            op_sym = rule.get("op")
            thr = float(rule.get("threshold"))
            if op_sym == ">=":
                z = (series >= thr).astype(int).fillna(0)
            elif op_sym == ">":
                z = (series > thr).astype(int).fillna(0)
            elif op_sym == "<=":
                z = (series <= thr).astype(int).fillna(0)
            elif op_sym == "<":
                z = (series < thr).astype(int).fillna(0)
            else:
                raise ValueError("Invalid op for derived_numeric_threshold")
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "count_present":
            feats = rule.get("features", [])
            if not isinstance(feats, list) or len(feats) == 0:
                raise ValueError("count_present requires non-empty 'features' list")
            min_count = int(rule.get("min_count", 1))
            present_values = rule.get("present_values")  # optional dict mapping feature->list of values
            common_values = rule.get("values")  # optional list applied to all features
            treat_nonzero = bool(rule.get("treat_nonzero_as_present", True))

            def present_mask(col: str) -> pd.Series:
                if col not in X.columns:
                    raise ValueError(f"Unknown feature '{col}' in count_present")
                s_ = X[col]
                mask = pd.Series(False, index=idx)
                # Feature-specific present values
                vals = None
                if isinstance(present_values, dict) and col in present_values:
                    vals = set(str(v) for v in present_values[col])
                elif isinstance(common_values, list):
                    vals = set(str(v) for v in common_values)
                if vals is not None:
                    mask = mask | s_.astype(str).isin(vals)
                if treat_nonzero and is_numeric_series(s_):
                    sn_ = pd.to_numeric(s_, errors="coerce")
                    mask = mask | (sn_ > 0)
                else:
                    mask = mask | s_.astype(str).str.strip().str.lower().isin(_TRUTHY_STRINGS)
                return mask.fillna(False)

            masks = [present_mask(c) for c in feats]
            count = sum(masks)
            z = (count >= min_count).astype(int)
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "logical":
            op_name = str(rule.get("op", "and")).lower()
            subrules = rule.get("rules", [])
            if not isinstance(subrules, list) or len(subrules) == 0:
                raise ValueError("logical rule requires non-empty 'rules' list")
            masks = [self._apply_rule_to_frame(sr, X, allow_cache=False) for sr in subrules]
            if op_name == "and":
                z = np.logical_and.reduce([m.astype(bool).values for m in masks])
                z = pd.Series(z, index=idx).astype(int)
                return self._cache_rule(cache_key, z) if cache_key else z
            elif op_name == "or":
                z = np.logical_or.reduce([m.astype(bool).values for m in masks])
                z = pd.Series(z, index=idx).astype(int)
                return self._cache_rule(cache_key, z) if cache_key else z
            else:
                raise ValueError("logical.op must be 'and' or 'or'")
        elif rtype == "percent_change":
            # Compare percent change between two columns (t0 -> t1)
            col0 = rule.get("feature_t0") or rule.get("before")
            col1 = rule.get("feature_t1") or rule.get("after")
            if not col0 or not col1:
                raise ValueError("percent_change requires 'feature_t0' and 'feature_t1'")
            if col0 not in X.columns or col1 not in X.columns:
                raise ValueError("Unknown columns in percent_change rule")
            a = self._num_col_from(X, col0).astype(float)
            b = self._num_col_from(X, col1).astype(float)
            denom = a.abs()
            # Handle denom==0 robustly
            delta = pd.Series(np.nan, index=idx, dtype=float)
            nonzero = denom > 0
            delta.loc[nonzero] = (b.loc[nonzero] - a.loc[nonzero]) / denom.loc[nonzero]
            # For denom==0, treat increase from 0 to >0 as +inf, decrease to <0 as -inf, equal as 0
            zero = ~nonzero
            if zero.any():
                bz = b.loc[zero]
                delta.loc[zero] = np.where(bz > 0, np.inf, np.where(bz < 0, -np.inf, 0.0))

            thr = rule.get("fraction")
            if thr is None:
                pct = rule.get("pct")
                if pct is None:
                    raise ValueError("percent_change requires 'fraction' or 'pct'")
                thr = float(pct) / 100.0
            else:
                thr = float(thr)
            op_sym = rule.get("op", ">=")
            direction = str(rule.get("direction", "increase")).lower()
            comp = None
            if direction == "increase":
                comp_series = delta
            elif direction == "decrease":
                comp_series = -delta
            else:
                comp_series = delta
            if op_sym == ">=":
                z = (comp_series >= thr).astype(int).fillna(0)
            elif op_sym == ">":
                z = (comp_series > thr).astype(int).fillna(0)
            elif op_sym == "<=":
                z = (comp_series <= thr).astype(int).fillna(0)
            elif op_sym == "<":
                z = (comp_series < thr).astype(int).fillna(0)
            else:
                raise ValueError("Invalid op for percent_change")
            return self._cache_rule(cache_key, z) if cache_key else z
        elif rtype == "zscore_threshold":
            # Standardize a numeric feature using cohort mean/std then threshold on z
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            sn = self._num_col_from(X, feat)
            mu, sd = self._get_mean_std(feat)
            denom = sd if sd > 1e-12 else 1e-12
            z = (sn - mu) / denom
            op_ = rule.get("op")
            thrz = float(rule.get("z"))
            if op_ == ">=":
                zz = (z >= thrz).astype(int).fillna(0)
            elif op_ == ">":
                zz = (z > thrz).astype(int).fillna(0)
            elif op_ == "<=":
                zz = (z <= thrz).astype(int).fillna(0)
            elif op_ == "<":
                zz = (z < thrz).astype(int).fillna(0)
            else:
                raise ValueError("Invalid op for zscore_threshold")
            return self._cache_rule(cache_key, zz) if cache_key else zz
        elif rtype == "quantile_threshold":
            # Threshold at a quantile of the training distribution
            if s is None:
                raise ValueError(f"Unknown feature in rule: {feat}")
            sn = self._num_col_from(X, feat)
            q = float(rule.get("q", 0.5))
            thr = self._get_quantile(feat, q)
            op_ = rule.get("op")
            if op_ == ">=":
                z = (sn >= thr).astype(int).fillna(0)
            elif op_ == ">":
                z = (sn > thr).astype(int).fillna(0)
            elif op_ == "<=":
                z = (sn <= thr).astype(int).fillna(0)
            elif op_ == "<":
                z = (sn < thr).astype(int).fillna(0)
            else:
                raise ValueError("Invalid op for quantile_threshold")
            return self._cache_rule(cache_key, z) if cache_key else z
        else:
            raise ValueError(f"Unsupported rule type: {rtype}")

    def _apply_rule(self, rule: Dict[str, Any]) -> pd.Series:
        return self._apply_rule_to_frame(rule, self.X, allow_cache=True)

    def evaluate_rule_auc(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        z_tr = self._apply_rule_to_frame(rule, self.X, allow_cache=True)
        auc_tr = None
        if self.y.nunique() >= 2 and z_tr.nunique() >= 2:
            auc_tr = float(roc_auc_score(self.y, z_tr))

        auc_ev = None
        if self.X_eval is not None and self.y_eval is not None:
            z_ev = self._apply_rule_to_frame(rule, self.X_eval, allow_cache=False)
            if self.y_eval.nunique() >= 2 and z_ev.nunique() >= 2:
                auc_ev = float(roc_auc_score(self.y_eval, z_ev))

        return {
            "auc": auc_ev if auc_ev is not None else auc_tr,
            "auc_train": auc_tr,
            "auc_eval": auc_ev,
            "n_train": int(len(z_tr)),
            "n_eval": int(len(self.X_eval)) if self.X_eval is not None else 0,
            "prevalence_train": float(z_tr.mean()) if len(z_tr) else float("nan"),
        }

    def rule_mask(self, rule: Dict[str, Any], *, use_eval: bool = True) -> np.ndarray:
        """Return a boolean mask (rule satisfied) aligned to the chosen split."""
        X = self.X_eval if (use_eval and self.X_eval is not None) else self.X
        y = self.y_eval if (use_eval and self.y_eval is not None) else self.y
        if X is None or y is None or len(X) == 0:
            return np.zeros(0, dtype=bool)
        z = self._apply_rule_to_frame(rule, X, allow_cache=(X is self.X))
        return (pd.to_numeric(z, errors="coerce").fillna(0).astype(int).values > 0)

    def evaluate_rule_coverage(self, rule: Dict[str, Any], *, use_eval: bool = True) -> Dict[str, Any]:
        """Compute simple coverage stats for a binary rule.

        Coverage is computed as P(rule=1 | y=1) for positives and P(rule=1 | y=0) for negatives
        on the chosen split.
        """
        X = self.X_eval if (use_eval and self.X_eval is not None) else self.X
        y = self.y_eval if (use_eval and self.y_eval is not None) else self.y
        if X is None or y is None or len(X) == 0:
            return {
                "n": 0,
                "n_pos": 0,
                "n_neg": 0,
                "prevalence": float("nan"),
                "pos_coverage": float("nan"),
                "neg_coverage": float("nan"),
            }
        mask = self.rule_mask(rule, use_eval=use_eval)
        y01 = pd.to_numeric(y, errors="coerce").fillna(0).astype(int).values
        pos = (y01 == 1)
        neg = (y01 == 0)
        n = int(len(y01))
        n_pos = int(pos.sum())
        n_neg = int(neg.sum())
        prevalence = float(mask.mean()) if n else float("nan")
        pos_cov = float(mask[pos].mean()) if n_pos else float("nan")
        neg_cov = float(mask[neg].mean()) if n_neg else float("nan")
        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "prevalence": prevalence,
            "pos_coverage": pos_cov,
            "neg_coverage": neg_cov,
        }

    def evaluate_score_auc(self, score_spec: Dict[str, Any], *, objective: str = "youden") -> Dict[str, Any]:
        """Backward-compatible wrapper; prefer `evaluate_score_metrics()`."""
        return self.evaluate_score_metrics(score_spec, objective=objective)

    # Minimal leakage-free helper: outcome prevalence only
    def outcome_prevalence(self) -> float:
        try:
            return float(self.y.mean())
        except Exception:
            return float(np.nan)

    # ===== NEW ANALYSIS TOOLS =====

    def get_correlation_matrix(self, top_k: int = 20) -> Dict[str, Any]:
        """Get correlation matrix for top numeric features (by variance).
        
        Helps agent identify redundant features and find predictive clusters.
        """
        num_cols = [c for c in self.X.columns if is_numeric_series(self.X[c])]
        if not num_cols:
            return {"error": "no numeric columns"}
        
        # Select top-k by variance
        variances = self._X_num[num_cols].var().sort_values(ascending=False)
        selected = list(variances.head(top_k).index)
        
        corr = self._X_num[selected].corr()
        # Return as nested dict for JSON serialization
        return {
            "features": selected,
            "correlations": {c: {c2: round(float(v), 3) for c2, v in corr[c].items()} for c in selected}
        }

    def get_feature_importance_univariate(self, top_k: int = 15) -> List[Dict[str, Any]]:
        """Rank features by univariate AUC with the outcome.
        
        Returns top-k features sorted by discriminative power.
        """
        results = []
        for col in self.X.columns:
            try:
                s = self._num_col(col) if col in self._X_num.columns else None
                if s is None or s.notna().sum() < 10:
                    continue
                # Fill NaN with median for AUC calculation
                s_filled = s.fillna(s.median())
                if s_filled.nunique() < 2 or self.y.nunique() < 2:
                    continue
                auc = roc_auc_score(self.y, s_filled)
                # Flip AUC if < 0.5 to show discriminative power
                disc_power = max(auc, 1 - auc)
                direction = "higher_risk" if auc >= 0.5 else "lower_risk"
                results.append({
                    "feature": col,
                    "auc": round(float(auc), 4),
                    "discriminative_power": round(float(disc_power), 4),
                    "direction": direction,
                    "missing_frac": round(float(s.isna().mean()), 3),
                })
            except Exception:
                continue
        
        results.sort(key=lambda x: x["discriminative_power"], reverse=True)
        return results[:top_k]

    def get_optimal_threshold(self, feature: str, n_candidates: int = 10, test_round_thresholds: bool = True) -> Dict[str, Any]:
        """Find optimal threshold for a numeric feature by testing multiple cutpoints.
        
        Returns the threshold that maximizes AUC, with sensitivity/specificity.
        Also tests "round" thresholds near the optimal for better interpretability.
        """
        if feature not in self.X.columns:
            return {"error": f"feature {feature} not found"}
        
        s = self._num_col(feature)
        if s.notna().sum() < 10:
            return {"error": "insufficient non-null values"}
        
        # Generate candidate thresholds at percentiles
        percentiles = np.linspace(10, 90, n_candidates)
        thresholds = [float(np.nanpercentile(s.dropna(), p)) for p in percentiles]
        
        best = {"auc": 0, "threshold": None, "op": None}
        for thr in thresholds:
            for op in [">=", "<"]:
                rule = {"type": "numeric_threshold", "feature": feature, "op": op, "threshold": thr}
                try:
                    m = self.evaluate_rule_auc(rule)
                    if m.get("auc") and m["auc"] > best["auc"]:
                        best = {"auc": m["auc"], "threshold": thr, "op": op, "prevalence": m.get("prevalence")}
                except Exception:
                    continue
        
        if best["threshold"] is None:
            return {"error": "no valid threshold found"}
        
        # Test round thresholds near the optimal for better interpretability
        if test_round_thresholds and best["threshold"] is not None:
            opt_thr = best["threshold"]
            opt_op = best["op"]
            # Determine rounding step based on magnitude
            if abs(opt_thr) < 0.01:
                steps = [0.001, 0.005, 0.01]
            elif abs(opt_thr) < 0.1:
                steps = [0.01, 0.05, 0.1]
            elif abs(opt_thr) < 1:
                steps = [0.1, 0.25, 0.5]
            elif abs(opt_thr) < 10:
                steps = [0.5, 1, 2]
            elif abs(opt_thr) < 100:
                steps = [1, 5, 10]
            elif abs(opt_thr) < 1000:
                steps = [10, 25, 50]
            else:
                steps = [50, 100, 250]
            
            round_candidates = set()
            for step in steps:
                # Round to nearest step
                rounded = round(opt_thr / step) * step
                # Also try floor and ceil
                round_candidates.add(rounded)
                round_candidates.add(round((opt_thr // step) * step, 4))
                round_candidates.add(round(((opt_thr // step) + 1) * step, 4))
            
            # Test each round candidate
            for round_thr in round_candidates:
                for op in [opt_op]:  # Only test the winning operator
                    rule = {"type": "numeric_threshold", "feature": feature, "op": op, "threshold": round_thr}
                    try:
                        m = self.evaluate_rule_auc(rule)
                        # Accept round threshold if AUC is within 0.5% of optimal
                        if m.get("auc") and m["auc"] >= best["auc"] - 0.005:
                            if m["auc"] > best["auc"] or (m["auc"] == best["auc"] and round_thr != opt_thr):
                                best = {"auc": m["auc"], "threshold": round_thr, "op": op, "prevalence": m.get("prevalence")}
                    except Exception:
                        continue
        
        # Calculate sensitivity/specificity at best threshold
        z = self._apply_rule({"type": "numeric_threshold", "feature": feature, "op": best["op"], "threshold": best["threshold"]})
        tp = ((z == 1) & (self.y == 1)).sum()
        fn = ((z == 0) & (self.y == 1)).sum()
        tn = ((z == 0) & (self.y == 0)).sum()
        fp = ((z == 1) & (self.y == 0)).sum()
        
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        
        return {
            "feature": feature,
            "best_threshold": round(best["threshold"], 4),
            "best_op": best["op"],
            "auc": round(best["auc"], 4),
            "sensitivity": round(sens, 3),
            "specificity": round(spec, 3),
            "prevalence": round(best.get("prevalence", 0), 3),
        }

    def get_missing_pattern_analysis(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """Analyze which features have informative missingness patterns.
        
        Returns features where missingness correlates with outcome.
        """
        results = []
        for col in self.X.columns:
            s = self.X[col]
            missing_frac = float(s.isna().mean())
            if missing_frac < 0.05 or missing_frac > 0.95:
                continue  # Skip if too few or too many missing
            
            # Test if missingness predicts outcome
            z = s.isna().astype(int)
            if z.nunique() < 2 or self.y.nunique() < 2:
                continue
            try:
                auc = roc_auc_score(self.y, z)
                disc_power = max(auc, 1 - auc)
                if disc_power > 0.52:  # Meaningful signal
                    results.append({
                        "feature": col,
                        "missing_frac": round(missing_frac, 3),
                        "missingness_auc": round(float(auc), 4),
                        "direction": "missing_higher_risk" if auc >= 0.5 else "missing_lower_risk",
                    })
            except Exception:
                continue
        
        results.sort(key=lambda x: abs(x["missingness_auc"] - 0.5), reverse=True)
        return results[:top_k]

    def get_interaction_candidates(self, feature1: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Find features that interact synergistically with a given feature.
        
        Tests AND combinations to find synergistic pairs.
        """
        if feature1 not in self.X.columns:
            return [{"error": f"feature {feature1} not found"}]
        
        # Get baseline AUC for feature1
        summ1 = self.get_variable_summary(feature1)
        thr1 = summ1.get("overall", {}).get("median")
        if thr1 is None:
            return [{"error": "cannot compute median for feature1"}]
        
        rule1 = {"type": "numeric_threshold", "feature": feature1, "op": ">=", "threshold": float(thr1)}
        try:
            m1 = self.evaluate_rule_auc(rule1)
            auc1 = m1.get("auc", 0.5)
        except Exception:
            auc1 = 0.5
        
        results = []
        for col in self.X.columns:
            if col == feature1 or not is_numeric_series(self.X[col]):
                continue
            
            summ2 = self.get_variable_summary(col)
            thr2 = summ2.get("overall", {}).get("median")
            if thr2 is None:
                continue
            
            rule2 = {"type": "numeric_threshold", "feature": col, "op": ">=", "threshold": float(thr2)}
            combo = {"type": "logical", "op": "and", "rules": [rule1, rule2]}
            
            try:
                m2 = self.evaluate_rule_auc(rule2)
                mc = self.evaluate_rule_auc(combo)
                auc2 = m2.get("auc", 0.5)
                auc_combo = mc.get("auc", 0.5)
                
                if auc_combo is None:
                    continue
                
                synergy = auc_combo - max(auc1, auc2)
                if synergy > 0.01:  # Meaningful synergy
                    results.append({
                        "feature2": col,
                        "auc_f1": round(float(auc1), 4),
                        "auc_f2": round(float(auc2), 4),
                        "auc_combo": round(float(auc_combo), 4),
                        "synergy": round(float(synergy), 4),
                    })
            except Exception:
                continue
        
        results.sort(key=lambda x: x["synergy"], reverse=True)
        return results[:top_k]

    def get_subgroup_analysis(self, feature: str, n_bins: int = 4) -> Dict[str, Any]:
        """Analyze outcome prevalence across subgroups defined by a feature.
        
        Helps identify non-linear relationships and risk strata.
        """
        if feature not in self.X.columns:
            return {"error": f"feature {feature} not found"}
        
        s = self._num_col(feature)
        if s.notna().sum() < 20:
            return {"error": "insufficient data"}
        
        # Create quantile-based bins
        try:
            bins = pd.qcut(s, q=n_bins, duplicates='drop')
            subgroups = []
            for bin_label in bins.cat.categories:
                mask = bins == bin_label
                n = int(mask.sum())
                if n < 5:
                    continue
                prev = float(self.y[mask].mean())
                subgroups.append({
                    "range": str(bin_label),
                    "n": n,
                    "outcome_prevalence": round(prev, 4),
                })
            
            return {
                "feature": feature,
                "overall_prevalence": round(float(self.y.mean()), 4),
                "subgroups": subgroups,
            }
        except Exception as e:
            return {"error": str(e)}

    def suggest_derived_features(self, top_k: int = 5) -> List[Dict[str, Any]]:
        """Suggest potentially useful derived features based on feature names.
        
        Looks for pairs that could form ratios, differences, or products.
        """
        suggestions = []
        num_cols = [c for c in self.X.columns if is_numeric_series(self.X[c])]
        
        # Common clinical ratios/combinations to look for
        patterns = [
            ("ratio", lambda a, b: f"{a} / {b}"),
            ("difference", lambda a, b: f"{a} - {b}"),
        ]
        
        # Find features with similar prefixes (e.g., systolic/diastolic BP)
        prefixes: Dict[str, List[str]] = {}
        for col in num_cols:
            # Extract prefix (up to first underscore or number)
            import re
            match = re.match(r'^([a-zA-Z]+)', col)
            if match:
                prefix = match.group(1).lower()
                if prefix not in prefixes:
                    prefixes[prefix] = []
                prefixes[prefix].append(col)
        
        # Test combinations within same prefix group
        for prefix, cols in prefixes.items():
            if len(cols) < 2:
                continue
            for i, c1 in enumerate(cols[:5]):
                for c2 in cols[i+1:5]:
                    for pattern_name, expr_fn in patterns:
                        expr = expr_fn(c1, c2)
                        try:
                            derived = _safe_eval_expr(expr, self.X)
                            if derived.notna().sum() < 10:
                                continue
                            derived_filled = derived.fillna(derived.median())
                            if derived_filled.nunique() < 2:
                                continue
                            auc = roc_auc_score(self.y, derived_filled)
                            disc = max(auc, 1 - auc)
                            if disc > 0.55:
                                suggestions.append({
                                    "expression": expr,
                                    "type": pattern_name,
                                    "auc": round(float(auc), 4),
                                    "discriminative_power": round(float(disc), 4),
                                })
                        except Exception:
                            continue
        
        suggestions.sort(key=lambda x: x["discriminative_power"], reverse=True)
        return suggestions[:top_k]

    def get_correlated_feature_groups(self, threshold: float = 0.7, top_k_features: int = 30) -> Dict[str, Any]:
        """Find groups of highly correlated features to help avoid redundant rule selection.
        
        Returns:
            - groups: List of feature sets where all pairs have |r| >= threshold
            - highly_correlated_pairs: List of (f1, f2, r) for pairs with |r| >= threshold
        """
        # Get top features by univariate importance
        try:
            top_feats = self.get_feature_importance_univariate(top_k=top_k_features)
            num_cols = [f["feature"] for f in top_feats if f["feature"] in self._X_num.columns]
        except Exception:
            num_cols = [c for c in self.X.columns if is_numeric_series(self.X[c])][:top_k_features]
        
        if len(num_cols) < 2:
            return {"groups": [], "highly_correlated_pairs": []}
        
        try:
            corr_matrix = self._X_num[num_cols].corr()
        except Exception:
            return {"groups": [], "highly_correlated_pairs": []}
        
        # Find all highly correlated pairs
        pairs = []
        for i, f1 in enumerate(num_cols):
            for f2 in num_cols[i+1:]:
                try:
                    r = abs(corr_matrix.loc[f1, f2])
                    if r >= threshold:
                        pairs.append({"feature1": f1, "feature2": f2, "correlation": round(r, 3)})
                except Exception:
                    continue
        
        # Build correlation graph for grouping
        from collections import defaultdict
        neighbors: Dict[str, Set[str]] = defaultdict(set)
        for p in pairs:
            neighbors[p["feature1"]].add(p["feature2"])
            neighbors[p["feature2"]].add(p["feature1"])
        
        # Find connected components (groups of correlated features)
        visited: Set[str] = set()
        groups = []
        for f in num_cols:
            if f in visited or f not in neighbors:
                continue
            # BFS to find connected component
            component = set()
            queue = [f]
            while queue:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                component.add(curr)
                for neighbor in neighbors[curr]:
                    if neighbor not in visited:
                        queue.append(neighbor)
            if len(component) > 1:
                groups.append(sorted(component))
        
        return {
            "groups": groups,
            "highly_correlated_pairs": pairs[:20],  # Limit output size
            "note": "Avoid selecting multiple features from the same group; they are likely redundant."
        }

    def get_coverage_analysis(self, rules: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze the coverage of positive cases by a set of rules.
        
        Returns:
            - union_coverage: Fraction of positives covered by at least one rule
            - per_rule_coverage: Coverage by each rule
            - uncovered_frac: Fraction of positives not covered by any rule
            - overlap_matrix: Jaccard similarity between rule pairs
        """
        y01 = pd.to_numeric(self.y, errors="coerce").fillna(0).astype(int).values
        pos_mask = (y01 == 1)
        n_pos = int(pos_mask.sum())
        
        if n_pos == 0:
            return {"error": "no positive cases"}
        
        masks = []
        per_rule = []
        for i, r in enumerate(rules):
            rule = r.get("rule", r) if isinstance(r, dict) else r
            try:
                m = self.rule_mask(rule, use_eval=False).astype(bool)
                rule_pos = np.logical_and(m, pos_mask)
                masks.append(rule_pos)
                per_rule.append({
                    "rule_idx": i,
                    "pos_covered": int(rule_pos.sum()),
                    "pos_coverage": round(rule_pos.sum() / n_pos, 3),
                })
            except Exception:
                masks.append(np.zeros_like(pos_mask, dtype=bool))
                per_rule.append({"rule_idx": i, "error": "could not evaluate"})
        
        # Union coverage
        union = np.zeros_like(pos_mask, dtype=bool)
        for m in masks:
            union = np.logical_or(union, m)
        union_pos = np.logical_and(union, pos_mask)
        
        # Overlap matrix (Jaccard on positives)
        n = len(masks)
        overlap = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                inter = np.logical_and(masks[i], masks[j]).sum()
                uni = np.logical_or(masks[i], masks[j]).sum()
                jac = float(inter / max(uni, 1))
                overlap[i][j] = round(jac, 3)
                overlap[j][i] = round(jac, 3)
        
        return {
            "n_positives": n_pos,
            "union_pos_covered": int(union_pos.sum()),
            "union_coverage": round(union_pos.sum() / n_pos, 3),
            "uncovered_frac": round(1 - union_pos.sum() / n_pos, 3),
            "per_rule": per_rule,
            "overlap_matrix": overlap,
            "note": "High overlap between rules suggests redundancy; try to maximize union coverage."
        }
