from agentscore_official import AgentScoreConfig, run_agentscore


def test_imports() -> None:
    assert AgentScoreConfig is not None
    assert run_agentscore is not None
