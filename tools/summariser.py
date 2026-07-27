import requests
import json

OLLAMA_URL = 'http://localhost:11434/api/chat'
MODEL = 'llama3'


def summarise_text(text: str) -> str:
    """
    AI-powered summariser using Ollama.
    Sends the raw text to the LLM and asks it to return a concise summary.
    (Level 1 extension: replaces the original extractive sentence-selection approach.)
    """
    payload = {
        'model': MODEL,
        'messages': [
            {
                'role': 'system',
                'content': (
                    'You are a summarisation assistant. '
                    'When given a block of text, return a concise summary in 3-5 bullet points. '
                    'Focus on the key facts and findings. Be brief and clear.'
                )
            },
            {
                'role': 'user',
                'content': f'Please summarise the following text:\n\n{text}'
            }
        ],
        'stream': False,
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()['message']['content']
    except requests.exceptions.ConnectionError:
        # Fallback to extractive method if Ollama is unavailable
        import re
        sentences = re.split(r'(?<=[.!?]) +', text.strip())
        return ' '.join(sentences[:5])
    except requests.exceptions.RequestException:
        import re
        sentences = re.split(r'(?<=[.!?]) +', text.strip())
        return ' '.join(sentences[:5])
