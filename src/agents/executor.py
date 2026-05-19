import autogen


class CodeExecutorAgent:
    """
    UserProxyAgent that executes Python code produced by the DataAnalyst.

    AutoGen's UserProxyAgent intercepts code blocks in assistant messages and
    runs them in the configured work_dir.  Setting human_input_mode="NEVER"
    makes the loop fully autonomous — no keyboard input needed.

    Docker sandbox is recommended for production use; set use_docker=True in
    config.yaml and ensure the Docker daemon is running.
    """

    def __init__(self, work_dir: str, use_docker: bool = False):
        self._agent = autogen.UserProxyAgent(
            name="CodeExecutor",
            human_input_mode="NEVER",
            # Allow up to 10 consecutive code-fix iterations before giving up
            max_consecutive_auto_reply=10,
            is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", ""),
            code_execution_config={
                "work_dir": work_dir,
                "use_docker": use_docker,
            },
        )

    @property
    def agent(self) -> autogen.UserProxyAgent:
        return self._agent
