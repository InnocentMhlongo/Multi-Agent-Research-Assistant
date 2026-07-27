import requests
import json
from orchestrator import ResearchOrchestrator

OLLAMA_URL = 'http://localhost:11434/api/chat'
MODEL = 'llama3'

RESEARCH_TOOL = {
    'name': 'run_research',
    'description': (
        'Search the web for a topic, summarise the findings, '
        'fact-check the summary, and return a formatted report with citations. '
        'Call this whenever the user asks you to research something new.'
    ),
    'params': '{"topic": "string"}'
}

SYSTEM_PROMPT = """You are a helpful research assistant with access to a research tool.

TOOL INSTRUCTIONS:
When the user asks you to research, look up, or find information about any topic,
you MUST respond with ONLY this exact JSON and nothing else — no explanation, no preamble:
  {"tool": "run_research", "args": {"topic": "<the topic>"}}

WHEN TO USE THE TOOL:
- "research X" → use the tool
- "look up X" → use the tool
- "find information about X" → use the tool
- Any request to gather new information on a subject → use the tool

WHEN NOT TO USE THE TOOL:
- Follow-up questions referencing a numbered result ("tell me more about the second one",
  "tell me more about the third one") — answer using the MEMORY section below instead.
- Simple conversational exchanges ("hello", "thank you")

CRITICAL: When you decide to use the tool, output ONLY the raw JSON object — nothing else.
No preamble, no explanation, no "Here is the JSON:". Just the JSON."""


class ConversationManager:
    def __init__(self):
        self.orchestrator = ResearchOrchestrator()
        self.history = []

    def _chat(self, messages: list[dict]) -> str:
        """Send messages to Ollama. Returns a human-readable error on failure."""
        payload = {
            'model': MODEL,
            'messages': messages,
            'stream': False,
        }
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()['message']['content']
        except requests.exceptions.ConnectionError:
            return (
                'I could not connect to Ollama. '
                'Please make sure it is running with: ollama serve'
            )
        except requests.exceptions.Timeout:
            return (
                'The request to Ollama timed out. '
                'The model may be too large for your machine — '
                'try switching to a smaller model like phi3 in base_agent.py.'
            )
        except requests.exceptions.RequestException as e:
            return f'An unexpected network error occurred: {e}'

    def _parse_tool_call(self, text: str) -> dict | None:
        """
        Try to parse the model response as a tool call JSON.
        Scans for the first '{' so it works even when the model adds preamble text.
        """
        try:
            clean = text.strip()
            start = clean.find('{')
            end = clean.rfind('}')
            if start != -1 and end != -1:
                candidate = clean[start:end + 1]
                data = json.loads(candidate)
                if 'tool' in data and 'args' in data:
                    return data
        except json.JSONDecodeError:
            pass
        return None

    def _build_messages(self, user_input: str) -> list[dict]:
        """Build the full message list: system + history + new user message."""
        system = self.system_message()
        return [system] + self.history + [{'role': 'user', 'content': user_input}]

    def system_message(self) -> dict:
        tool_desc = (
            f'\n\nAvailable tool:\n'
            f'  - {RESEARCH_TOOL["name"]}: {RESEARCH_TOOL["description"]}\n'
            f'  Parameters: {RESEARCH_TOOL["params"]}'
        )
        # Level 4: Inject the full stored memory with clear numbered labels
        # so the LLM can correctly answer "tell me more about the Nth one"
        # using real stored data rather than hallucinating.
        memory_context = self.orchestrator._memory_context()
        if memory_context:
            memory_section = (
                '\n\nMEMORY — use these numbered entries to answer follow-up questions.\n'
                'When the user says "the first one" use entry [1], '
                '"the second one" use entry [2], etc.:\n'
                + memory_context
            )
        else:
            memory_section = ''
        return {'role': 'system', 'content': SYSTEM_PROMPT + tool_desc + memory_section}

    def send(self, user_input: str) -> str:
        """
        Send a user message, handle any tool call, and return
        the final assistant reply to display to the user.
        """
        messages = self._build_messages(user_input)
        reply = self._chat(messages)
        tool_call = self._parse_tool_call(reply)

        if tool_call and tool_call['tool'] == 'run_research':
            topic = tool_call['args'].get('topic', user_input)
            print(f'\n[ConversationManager] Research triggered for: "{topic}"')

            # Run the full research pipeline
            report = self.orchestrator.run(topic)
            print(f'\n{report}\n')

            # Inject the report back into conversation so model responds naturally.
            # We rebuild messages here so the updated memory (just saved by
            # orchestrator.run) is included in the system prompt for the final reply.
            messages = self._build_messages(user_input)
            messages.append({'role': 'assistant', 'content': reply})
            messages.append({
                'role': 'user',
                'content': (
                    f'Here are the research results:\n\n{report}\n\n'
                    f'Please give a short, friendly 2-3 sentence response acknowledging '
                    f'the research is done and highlighting one interesting finding. '
                    f'Do NOT repeat the full report or memory. Do NOT output JSON.'
                )
            })
            final_reply = self._chat(messages)

            self.history.append({'role': 'user', 'content': user_input})
            self.history.append({'role': 'assistant', 'content': final_reply})
            return final_reply
        else:
            self.history.append({'role': 'user', 'content': user_input})
            self.history.append({'role': 'assistant', 'content': reply})
            return reply
