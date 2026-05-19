import autogen


class DataAnalystAgent:
    """
    Specialist agent that plans and writes the EDA code.

    It receives dataset metadata (shape, dtypes, sample rows) and a list of
    analysis goals, then produces self-contained Python scripts that use
    pandas, matplotlib, and seaborn.  It imports from src.tools.visualizer
    for chart helpers to keep generated code concise and reliable.

    The agent declares TERMINATE in its final message so the GroupChatManager
    knows the conversation is complete.
    """

    SYSTEM_MESSAGE = """\
You are a senior data analyst. When given a dataset path, its metadata, and a
set of analysis goals, you do the following in order:

1. Write a Python script that:
   - Loads the dataset using pandas.
   - Prints shape, dtypes, null counts, and a 5-row sample.
   - Computes and prints descriptive statistics (df.describe(include='all')).
   - Imports src.tools.visualizer and calls:
       visualizer.distribution_plots(df, OUTPUT_DIR)
       visualizer.correlation_heatmap(df, OUTPUT_DIR)
       visualizer.categorical_bar_charts(df, OUTPUT_DIR)
     (skip visualizer functions that are inapplicable given the dtypes).
   - If a datetime column exists, calls visualizer.timeseries_plot(...).
   - Ends by printing a bullet-point "Key Findings" section.

2. Always set OUTPUT_DIR = "<output_dir from config>" at the top of the script.
3. Do NOT use plt.show() — charts must be saved to disk only.
4. Import everything at the top; write complete, runnable Python.
5. After the Critic approves the analysis, append exactly: TERMINATE
"""

    def __init__(self, llm_config: dict):
        self._agent = autogen.AssistantAgent(
            name="DataAnalyst",
            system_message=self.SYSTEM_MESSAGE,
            llm_config=llm_config,
        )

    @property
    def agent(self) -> autogen.AssistantAgent:
        return self._agent
