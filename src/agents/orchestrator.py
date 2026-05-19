import json
import logging

import autogen

from src.agents.analyst import DataAnalystAgent
from src.agents.critic import CriticAgent
from src.agents.executor import CodeExecutorAgent
from src.tools.loader import get_dataset_summary, load_dataset

logger = logging.getLogger(__name__)


class AnalysisOrchestrator:
    """
    Wires the three agents into an AutoGen GroupChat and drives the full
    analysis lifecycle:

        CodeExecutor  →  DataAnalyst  ←→  Critic
                              │
                           GroupChatManager (LLM-based speaker selection)

    The CodeExecutor initiates the chat (it carries the user request), the
    DataAnalyst writes and iteratively refines the code, and the Critic
    approves or requests changes.  The loop ends when the DataAnalyst emits
    TERMINATE after receiving Critic approval.
    """

    def __init__(self, cfg: dict):
        llm_config = {
            "config_list": [
                {
                    "model": cfg["ollama"]["model"],
                    "base_url": cfg["ollama"]["base_url"],
                    "api_key": cfg["ollama"]["api_key"],
                    "api_type": "openai",
                }
            ],
            "temperature": cfg["ollama"]["temperature"],
            # Cache LLM responses to avoid re-calling for identical prompts
            "cache_seed": 42,
        }

        self._cfg = cfg
        self._analyst = DataAnalystAgent(llm_config)
        self._executor = CodeExecutorAgent(
            work_dir=cfg["analysis"]["work_dir"],
            use_docker=cfg["analysis"].get("use_docker", False),
        )
        self._critic = CriticAgent(llm_config)

        group_chat = autogen.GroupChat(
            agents=[
                self._executor.agent,
                self._analyst.agent,
                self._critic.agent,
            ],
            messages=[],
            max_round=cfg["analysis"]["max_rounds"],
            speaker_selection_method="auto",
        )
        self._manager = autogen.GroupChatManager(
            groupchat=group_chat,
            llm_config=llm_config,
        )
        # Keep a reference so callers can inspect the full conversation
        self._group_chat = group_chat

    def run(self, dataset_path: str, goals: list[str]) -> dict:
        """
        Load the dataset, build the initial prompt, kick off the GroupChat,
        and return a summary dict with findings and conversation metadata.
        """
        df = load_dataset(dataset_path)
        summary = get_dataset_summary(df)

        prompt = _build_prompt(dataset_path, summary, goals, self._cfg)
        logger.info(f"Starting analysis — {len(goals)} goal(s), dataset: {dataset_path}")

        self._executor.agent.initiate_chat(self._manager, message=prompt)

        messages = self._group_chat.messages
        findings = _extract_findings(messages)
        charts = _list_charts(self._cfg["analysis"]["output_dir"])

        return {
            "dataset": dataset_path,
            "shape": summary["shape"],
            "goals": goals,
            "findings": findings,
            "charts": charts,
            "turns": len(messages),
        }


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _build_prompt(
    dataset_path: str, summary: dict, goals: list[str], cfg: dict
) -> str:
    goals_str = "\n".join(f"  {i + 1}. {g}" for i, g in enumerate(goals))
    meta = json.dumps(
        {k: v for k, v in summary.items() if k != "describe"},
        indent=2,
        default=str,
    )
    return (
        f"Dataset path : {dataset_path}\n"
        f"Output dir   : {cfg['analysis']['output_dir']}\n\n"
        f"Dataset metadata:\n{meta}\n\n"
        f"Analysis goals:\n{goals_str}\n\n"
        "DataAnalyst, please begin the analysis."
    )


def _extract_findings(messages: list[dict]) -> str:
    """Return the last substantive DataAnalyst message (the Key Findings block)."""
    for msg in reversed(messages):
        if msg.get("name") == "DataAnalyst":
            content = msg.get("content", "").strip()
            if content and "TERMINATE" not in content:
                return content
    return "Analysis complete — see output directory for charts."


def _list_charts(output_dir: str) -> list[str]:
    """Collect paths of generated chart files."""
    import os
    if not os.path.isdir(output_dir):
        return []
    return sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.endswith(".png")
    )
