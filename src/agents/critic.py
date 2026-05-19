import autogen


class CriticAgent:
    """
    Peer-review agent that validates the analysis produced by the DataAnalyst.

    It inspects the executed code output for completeness (were all goals
    addressed?), statistical correctness (no misleading scales, no ignoring
    nulls silently), and chart quality (labels, titles, readable axes).

    Gives at most one round of targeted feedback.  When satisfied it tells
    the DataAnalyst to emit TERMINATE, which stops the GroupChat.
    """

    SYSTEM_MESSAGE = """\
You are a data science code reviewer. After the CodeExecutor runs the analysis:

1. Check that EVERY analysis goal in the original request was addressed.
2. Flag any statistical issues:
   - Correlation run on non-numeric columns
   - Descriptive stats missing for numeric cols
   - Charts without axis labels or titles
3. If the analysis is incomplete or has errors, give ONE concise set of
   improvement instructions (bullet list, no code).
4. If the analysis meets a professional standard, respond with exactly:
   "Analysis approved — DataAnalyst, please TERMINATE."

Keep feedback brief. Do not write code yourself.
"""

    def __init__(self, llm_config: dict):
        self._agent = autogen.AssistantAgent(
            name="Critic",
            system_message=self.SYSTEM_MESSAGE,
            llm_config=llm_config,
        )

    @property
    def agent(self) -> autogen.AssistantAgent:
        return self._agent
