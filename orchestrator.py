import json
import requests

from agents.search_agent import SearchAgent
from agents.summariser_agent import SummariserAgent
from agents.citation_agent import CitationAgent
from agents.fact_checker_agent import FactCheckerAgent

OLLAMA_URL = 'http://localhost:11434/api/chat'
MODEL = 'llama3'

# The full default pipeline — always used as the fallback
DEFAULT_PIPELINE = ['SearchAgent', 'SummariserAgent', 'CitationAgent', 'FactCheckerAgent']
AVAILABLE_AGENTS = set(DEFAULT_PIPELINE)


class ResearchOrchestrator:
    def __init__(self):
        print('Initialising agents...')
        self.search_agent = SearchAgent()
        self.summariser_agent = SummariserAgent()
        self.citation_agent = CitationAgent()
        self.fact_checker_agent = FactCheckerAgent()

        # Level 4 — Memory: stores each completed research run
        self.memory: list[dict] = []

        print('All agents ready.\n')

    # ── Level 3: Dynamic Routing ────────────────────────────────────────────

    def _decide_agents(self, query: str) -> list[str]:
        """
        Ask Ollama which agents should handle this query and in what order.
        Always ensures the full pipeline runs — the LLM can only reorder,
        not remove agents — to avoid partial outputs like the missing
        CitationAgent/FactCheckerAgent issue seen in testing.
        Falls back to DEFAULT_PIPELINE if the response cannot be parsed.
        """
        prompt = (
            'You are an orchestrator for a research assistant system. '
            'Given a user query, decide the best ORDER to run these agents:\n\n'
            '  - SearchAgent: searches the web for information\n'
            '  - SummariserAgent: summarises raw text into bullet points\n'
            '  - CitationAgent: formats sources as APA citations\n'
            '  - FactCheckerAgent: checks a summary for false or dubious claims\n\n'
            'RULES:\n'
            '  1. You MUST include ALL four agents.\n'
            '  2. SearchAgent must always come first.\n'
            '  3. SummariserAgent must come before FactCheckerAgent.\n'
            '  4. Respond with ONLY a valid JSON array, no explanation.\n\n'
            'Example response:\n'
            '["SearchAgent", "SummariserAgent", "CitationAgent", "FactCheckerAgent"]\n\n'
            f'Query: "{query}"\n\n'
            'JSON array only:'
        )
        payload = {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': prompt}],
            'stream': False,
        }
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            response.raise_for_status()
            text = response.json()['message']['content'].strip()
            # Strip markdown fences if present
            clean = text.strip('`').strip()
            # Find the JSON array even if surrounded by text
            start = clean.find('[')
            end = clean.rfind(']')
            if start != -1 and end != -1:
                agents = json.loads(clean[start:end + 1])
                # Keep only valid names, then add any missing ones in default order
                valid = [a for a in agents if a in AVAILABLE_AGENTS]
                for a in DEFAULT_PIPELINE:
                    if a not in valid:
                        valid.append(a)
                print(f'  [Orchestrator] Dynamic routing selected: {valid}')
                return valid
        except Exception as e:
            print(f'  [Orchestrator] Routing decision failed ({e}), using default pipeline.')

        return DEFAULT_PIPELINE

    # ── Level 4: Memory helpers ─────────────────────────────────────────────

    def _save_to_memory(self, query: str, results: list, summary: str,
                        citations: list, fact_check: str):
        """Append a completed research run to session memory."""
        self.memory.append({
            'query': query,
            'results': results,
            'summary': summary,
            'citations': citations,
            'fact_check': fact_check,
        })

    def _memory_context(self) -> str:
        """
        Plain-text summary of everything stored in memory so far.
        Injected into the ConversationManager system prompt so the LLM
        can answer follow-up questions like 'tell me more about the first one'
        using real stored data rather than hallucinating.
        Numbers are written in both digit and word form so the model maps
        'the third one' → Entry [3] correctly.
        """
        if not self.memory:
            return ''
        ordinals = ['first', 'second', 'third', 'fourth', 'fifth',
                    'sixth', 'seventh', 'eighth', 'ninth', 'tenth']
        lines = []
        for i, entry in enumerate(self.memory, 1):
            ordinal = ordinals[i - 1] if i <= len(ordinals) else str(i)
            lines.append(
                f'Entry [{i}] — the {ordinal} research topic: "{entry["query"]}"'
            )
            lines.append(f'  Summary: {entry["summary"][:400]}')
            if entry['citations']:
                lines.append(f'  Sources ({len(entry["citations"])} total):')
                for c in entry['citations'][:3]:
                    lines.append(f'    - {c}')
            if entry['fact_check']:
                lines.append(f'  Fact-check: {entry["fact_check"][:250]}')
            lines.append('')
        return '\n'.join(lines)

    def get_memory_entry(self, index: int) -> dict | None:
        """Return a specific memory entry by 1-based index."""
        try:
            return self.memory[index - 1]
        except IndexError:
            return None

    # ── Main pipeline ───────────────────────────────────────────────────────

    def run(self, query: str) -> str:
        """
        Orchestrate the full research pipeline with dynamic routing and memory.
        """
        print(f'Orchestrator received query: "{query}"\n')

        if self.memory:
            print(self._memory_context())
            print()

        try:
            # ── Level 3: Ask LLM which agents to use and in what order ───
            print('[Routing] Asking LLM which agents to use...')
            agent_sequence = self._decide_agents(query)
            print(f'[Routing] Pipeline: {" → ".join(agent_sequence)}\n')

            results = []
            summary = ''
            citations = []
            fact_check = ''

            # ── Execute agents in the decided order ──────────────────────
            for step, agent_name in enumerate(agent_sequence, 1):

                if agent_name == 'SearchAgent':
                    print(f'[Step {step}] Dispatching SearchAgent...')
                    results = self.search_agent.run(query)
                    if not results:
                        return 'No results found. Try a different query.'
                    print(f'  Found {len(results)} results.\n')

                elif agent_name == 'SummariserAgent':
                    print(f'[Step {step}] Dispatching SummariserAgent...')
                    combined_text = ' '.join(r.get('snippet', '') for r in results)
                    summary = self.summariser_agent.run(combined_text)
                    print('  Summary complete.\n')

                elif agent_name == 'CitationAgent':
                    print(f'[Step {step}] Dispatching CitationAgent...')
                    citations = self.citation_agent.run(results)
                    print('  Citations formatted.\n')

                elif agent_name == 'FactCheckerAgent':
                    if summary:
                        print(f'[Step {step}] Dispatching FactCheckerAgent...')
                        fact_check = self.fact_checker_agent.run(summary)
                        print('  Fact-check complete.\n')
                    else:
                        print(f'[Step {step}] Skipping FactCheckerAgent — no summary yet.\n')

            # ── Level 4: Save to memory ──────────────────────────────────
            self._save_to_memory(query, results, summary, citations, fact_check)
            print(f'[Memory] Session now has {len(self.memory)} research entry/entries.\n')

            return self._compile_report(query, summary, citations, fact_check)

        except Exception as e:
            return (
                f'The research pipeline encountered a problem and could not '
                f'complete. Error: {e}. '
                f'Check that Ollama is running and try again.'
            )

    def _compile_report(self, query, summary, citations, fact_check=''):
        lines = [
            'RESEARCH REPORT',
            f'Query: {query}',
            '=' * 50,
            '',
            'SUMMARY',
            '-' * 30,
            summary if summary else '(No summary generated)',
            '',
            'FACT-CHECK',
            '-' * 30,
            fact_check if fact_check else '(Fact-check not run)',
            '',
            'SOURCES',
            '-' * 30,
        ]
        for i, c in enumerate(citations, 1):
            lines.append(f'[{i}] {c}')
        return '\n'.join(lines)
