"""
Unit tests for agent construction.
Validates agent names, system messages, and config wiring — no LLM calls made.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.agents.analyst import DataAnalystAgent
from src.agents.critic import CriticAgent
from src.agents.executor import CodeExecutorAgent


DUMMY_LLM_CONFIG = {
    "config_list": [{"model": "llama3.2", "base_url": "http://localhost:11434/v1", "api_key": "x"}],
    "temperature": 0.2,
    "cache_seed": None,
}


class TestDataAnalystAgent:
    def test_agent_name(self):
        a = DataAnalystAgent(DUMMY_LLM_CONFIG)
        assert a.agent.name == "DataAnalyst"

    def test_system_message_contains_key_instructions(self):
        a = DataAnalystAgent(DUMMY_LLM_CONFIG)
        msg = a.agent.system_message
        assert "TERMINATE" in msg
        assert "pandas" in msg.lower()
        assert "OUTPUT_DIR" in msg

    def test_llm_config_passed_through(self):
        a = DataAnalystAgent(DUMMY_LLM_CONFIG)
        assert a.agent.llm_config["temperature"] == 0.2


class TestCriticAgent:
    def test_agent_name(self):
        c = CriticAgent(DUMMY_LLM_CONFIG)
        assert c.agent.name == "Critic"

    def test_system_message_does_not_write_code(self):
        c = CriticAgent(DUMMY_LLM_CONFIG)
        # The critic must be instructed NOT to write code itself
        assert "Do not write code" in c.agent.system_message


class TestCodeExecutorAgent:
    def test_agent_name(self):
        e = CodeExecutorAgent(work_dir="/tmp/test_work")
        assert e.agent.name == "CodeExecutor"

    def test_human_input_never(self):
        e = CodeExecutorAgent(work_dir="/tmp/test_work")
        assert e.agent.human_input_mode == "NEVER"

    def test_termination_condition(self):
        e = CodeExecutorAgent(work_dir="/tmp/test_work")
        term = e.agent.is_termination_msg
        assert term({"content": "Analysis done. TERMINATE"}) is True
        assert term({"content": "Here is my analysis..."}) is False

    def test_docker_flag_propagated(self):
        e = CodeExecutorAgent(work_dir="/tmp", use_docker=True)
        assert e.agent.code_execution_config["use_docker"] is True
