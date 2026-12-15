import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agents.tools import search_arxiv

load_dotenv()

# 5 itérations pour éviter la boucle infinie
MAX_ITERS = 5
SYSTEM = (
    "Tu es un assistant de veille scientifique. Utilise l'outil search_arxiv pour "
    "trouver des articles, puis réponds en citant titre, auteurs et identifiant arXiv. "
    "N'invente jamais d'article."
)

SEARCH_DECL = types.FunctionDeclaration(
    name="search_arxiv",
    description="Recherche des articles scientifiques sur arXiv (les plus récents d'abord).",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Mots-clés de recherche"},
            "max_results": {"type": "integer", "description": "Nombre d'articles (1 à 50)"},
        },
        "required": ["query"],
    },
)

TOOLS = {"search_arxiv": search_arxiv}


def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Exécute un outil. Les erreurs sont renvoyées au LLM, pas levées."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"outil inconnu: {name}"}
    try:
        result = fn(**args)
        return {"result": [p.model_dump(mode="json") for p in result]}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_agent(question: str, client=None, model: str | None = None) -> str:
    client = client or genai.Client()
    model = model or os.environ["GEMINI_MODEL"]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=[SEARCH_DECL])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

    for _ in range(MAX_ITERS):
        resp = client.models.generate_content(model=model, contents=contents, config=config)
        calls = resp.function_calls
        if not calls:
            return resp.text
        contents.append(resp.candidates[0].content)
        parts = [
            types.Part.from_function_response(
                name=c.name, response=execute_tool(c.name, dict(c.args or {}))
            )
            for c in calls
        ]
        contents.append(types.Content(role="user", parts=parts))
    return "Limite d'itérations atteinte sans réponse finale."


if __name__ == "__main__":
    print(run_agent("Quels articles récents parlent du protocole MCP ?"))