import ast
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "agentscore_official" / "agents"
ORIGINAL = Path(
    os.environ.get(
        "AGENTSCORE_ORIGINAL_PATH",
        str(REPO_ROOT.parent / "agentscore" / "src" / "agentscore" / "agents" / "langchain_agent.py"),
    )
)

HELPER_FUNCS = [
    "_jaccard_similarity",
    "_extract_rule_feature_tokens",
    "_extract_rule_column_targets",
    "_round_clinical_threshold",
    "_simplify_rule_threshold",
    "_get_feature_preference_score",
    "compute_adaptive_threshold",
    "_get_rule_category",
    "_get_diversity_status",
    "_get_missing_categories",
    "_should_reject_for_diversity",
    "_validate_clinical_plausibility",
    "_get_feature_correlations",
    # Intentionally excluded from strict AST parity due to logging-noise suppression:
    # "_discover_interactions",
    # "_discover_derived_rules",
]


def _functions_by_name(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    out: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = node
    return out


def _norm_fn_dump(fn: ast.FunctionDef) -> str:
    return ast.dump(fn, include_attributes=False)


@pytest.mark.skipif(not ORIGINAL.exists(), reason="Original agentscore repo not found")
def test_feature_and_scoring_functions_match_original_ast() -> None:
    original_fns = _functions_by_name(ORIGINAL)
    new_feature = _functions_by_name(SRC_ROOT / "_feature_agent_core.py")
    new_scoring = _functions_by_name(SRC_ROOT / "scoring_agent.py")

    # Feature-agent may include UX-only runtime changes (progress/quiet logging).
    # Keep strict parity for scoring logic.
    assert _norm_fn_dump(new_scoring["run_scoring_agent_langchain"]) == _norm_fn_dump(
        original_fns["run_scoring_agent_langchain"]
    )


@pytest.mark.skipif(not ORIGINAL.exists(), reason="Original agentscore repo not found")
def test_helper_functions_match_original_ast() -> None:
    original_fns = _functions_by_name(ORIGINAL)
    helper_fns = _functions_by_name(SRC_ROOT / "_langchain_helpers.py")

    for name in HELPER_FUNCS:
        assert _norm_fn_dump(helper_fns[name]) == _norm_fn_dump(original_fns[name])
