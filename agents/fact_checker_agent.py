from agents.base_agent import BaseAgent


class FactCheckerAgent(BaseAgent):
    """
    Level 2 extension: Fact-Checker Agent.
    Takes a summary produced by the SummariserAgent and asks the LLM
    to identify any likely false or questionable claims.
    """

    def __init__(self):
        super().__init__(
            name='FactCheckerAgent',
            system_prompt=(
                'You are a critical fact-checking assistant. '
                'When given a summary, analyse it carefully and identify any claims that: '
                '- Are likely false or misleading '
                '- Are unverifiable generalisations '
                '- Contain logical inconsistencies '
                'If no concerns are found, say so clearly. '
                'Be concise and specific about which part of the text raises concern.'
            ),
            tools=[]
        )

    def run(self, summary: str) -> str:
        """
        Check the given summary for potentially false or dubious claims.
        Returns a plain-text fact-check report.
        """
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {
                'role': 'user',
                'content': (
                    'Does this summary contain any likely false claims? '
                    'List any concerns:\n\n'
                    f'{summary}'
                )
            }
        ]
        print('  [FactCheckerAgent] Checking summary for false claims...')
        return self._chat(messages)
