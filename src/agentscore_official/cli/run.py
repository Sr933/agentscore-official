from __future__ import annotations

import hydra
import pandas as pd
from omegaconf import DictConfig

from ..api import AgentScoreConfig, run_agentscore


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if not cfg.data.x_train_path or not cfg.data.y_train_path or not cfg.data.x_test_path or not cfg.data.y_test_path:
        raise ValueError("Set data.x_train_path, data.y_train_path, data.x_test_path, data.y_test_path")

    X_train = pd.read_csv(cfg.data.x_train_path)
    y_train = pd.read_csv(cfg.data.y_train_path).iloc[:, 0]
    X_test = pd.read_csv(cfg.data.x_test_path)
    y_test = pd.read_csv(cfg.data.y_test_path).iloc[:, 0]

    config = AgentScoreConfig(
        model_name=cfg.model.model_name,
        feature_max_rules=int(cfg.model.feature_max_rules),
        feature_iterations=int(cfg.model.feature_iterations),
        feature_auc_threshold=cfg.model.feature_auc_threshold,
        score_refine_steps=int(cfg.model.score_refine_steps),
        temperature=float(cfg.model.temperature),
        validate_clinical_plausibility=bool(cfg.model.validate_clinical_plausibility),
        discover_interactions=bool(cfg.model.discover_interactions),
        enforce_diversity=bool(cfg.model.enforce_diversity),
        score_diversification=bool(cfg.model.score_diversification),
        diversify_jaccard_threshold=float(cfg.model.diversify_jaccard_threshold),
        diversify_min_pos_gain=float(cfg.model.diversify_min_pos_gain),
        proposal_tracking=bool(cfg.model.proposal_tracking),
        verbose=bool(cfg.run.verbose),
        task_description=str(cfg.model.task_description),
    )

    out = run_agentscore(X_train, y_train, X_test, y_test, config=config)
    print("Returned keys:", sorted(out.keys()))


if __name__ == "__main__":
    main()
