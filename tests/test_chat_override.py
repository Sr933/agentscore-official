from agentscore_official.chat_override import temporary_chat_function
from agentscore_official.agents import feature_agent, langchain_agent, llm_client, scoring_agent


def test_temporary_chat_function_patches_all_targets() -> None:
    original_llm = llm_client.chat_gpt
    original_feature = feature_agent.chat_gpt
    original_scoring = scoring_agent.chat_gpt
    original_langchain = langchain_agent.chat_gpt

    def custom_chat(*args, **kwargs):
        return "ok"

    with temporary_chat_function(custom_chat):
        assert llm_client.chat_gpt is not original_llm
        assert feature_agent.chat_gpt is not original_feature
        assert scoring_agent.chat_gpt is not original_scoring
        assert langchain_agent.chat_gpt is not original_langchain
        assert llm_client.chat_gpt("x") == "ok"

    assert llm_client.chat_gpt is original_llm
    assert feature_agent.chat_gpt is original_feature
    assert scoring_agent.chat_gpt is original_scoring
    assert langchain_agent.chat_gpt is original_langchain
