"""
llm_client.py — Cliente OpenAI (real) y simulador para testing.

Dos implementaciones que comparten la misma interfaz:
  - LLMClient: llamadas reales a gpt-6-luna
  - SimulatedLLMClient: respuestas ficticias, sin API cost

Ambas:
  - Respetan los 9 límites del combate (modelo, reasoning, llamadas, tokens, tiempo)
  - Emiten eventos al bus
  - Parsean tool calls correctamente
  - Cuentan tokens: input + output acumulados (reasoning ⊆ output)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore

import config
import events


# ===================================================================
# TIPOS: RESPUESTA DEL LLM
# ===================================================================


@dataclass
class ToolCall:
    """Una llamada a una herramienta dentro de una respuesta LLM."""

    id: str  # call_id del API
    name: str  # nombre de la herramienta
    arguments: dict[str, Any]  # argumentos parseados


@dataclass
class CallResponse:
    """Respuesta de una llamada LLM (real o simulada).

    Atributos
    ---------
    text
        Texto de respuesta directa (None si solo hay tool_calls).
    tool_calls
        Lista de ToolCall si el modelo pidió herramientas.
    usage
        Dict con tokens usados:
          - input_tokens (int)
          - output_tokens (int)
          - reasoning_tokens (int, dentro de output_tokens)
          - cached_input_tokens (int, dentro de input_tokens)
    model
        Nombre del modelo usado (ej: "gpt-6-luna").
    """

    text: str | None = None
    tool_calls: list[ToolCall] | None = None
    usage: dict[str, int] = None  # type: ignore
    model: str = "gpt-6-luna"

    def __post_init__(self):
        if self.usage is None:
            self.usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "cached_input_tokens": 0,
            }


# ===================================================================
# CLIENTE REAL (OpenAI API)
# ===================================================================


class LLMClient:
    """Cliente real a OpenAI gpt-6-luna.

    Precondiciones
    ---------------
    - gpt-6-luna debe existir en la cuenta (verificado en runner.py).
    - API key en config.require_api_key().
    - Temperature no es soportado (config.TEMPERATURE_SUPPORTED = False).
    """

    def __init__(self):
        if OpenAI is None:
            raise RuntimeError(
                "openai no está instalado. Instala con: pip install openai"
            )
        self.api_key = config.require_api_key()
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-6-luna"

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        run_id: str = "",
    ) -> CallResponse:
        """Hace una llamada a gpt-6-luna.

        Parámetros
        ----------
        messages
            Lista de dicts con 'role' y 'content' (formato OpenAI).
        tools
            Herramientas disponibles (formato OpenAI function calling).
        run_id
            ID de la ejecución (para eventos).

        Retorna
        -------
        CallResponse
            Respuesta parseada con texto, tool_calls y tokens.

        Lanza
        -----
        Exception
            Si la API falla (API_ERROR).
        ValueError
            Si la respuesta es inválida (INVALID_RESPONSE).
        """
        try:
            # Parámetros base (sin temperature, que no es soportado)
            kwargs = {
                "model": self.model,
                "messages": messages,
                "reasoning": {"effort": "low"},  # Condición 2 del combate
            }

            # Herramientas si existen
            if tools:
                kwargs["tools"] = tools

            # Llamada real
            wall_start = time.time()
            response = self.client.messages.create(**kwargs)
            wall_elapsed = time.time() - wall_start

            # Parsear respuesta
            call_response = self._parse_response(response)

            # Emitir evento
            events.emit(
                events.Event(
                    type=events.EventType.LLM_CALL_FINISHED,
                    run_id=run_id,
                    payload={
                        "model": self.model,
                        "input_tokens": call_response.usage["input_tokens"],
                        "output_tokens": call_response.usage["output_tokens"],
                        "reasoning_tokens": call_response.usage["reasoning_tokens"],
                        "cached_input_tokens": call_response.usage[
                            "cached_input_tokens"
                        ],
                        "wall_time_sec": wall_elapsed,
                        "has_text": call_response.text is not None,
                        "n_tool_calls": len(call_response.tool_calls or []),
                    },
                )
            )

            return call_response

        except Exception as e:
            # Emitir error
            events.emit(
                events.Event(
                    type=events.EventType.API_ERROR,
                    run_id=run_id,
                    payload={"error": str(e)},
                )
            )
            raise

    def _parse_response(self, response: Any) -> CallResponse:
        """Parsea la respuesta raw de OpenAI."""
        # Extraer tokens con el mapeo de config
        usage_map = config.USAGE_FIELD_MAP
        input_tokens = self._get_nested(response.usage, usage_map["input_tokens"])
        output_tokens = self._get_nested(response.usage, usage_map["output_tokens"])
        reasoning_tokens = self._get_nested(
            response.usage, usage_map["reasoning_tokens"], default=0
        )
        cached_input_tokens = self._get_nested(
            response.usage, usage_map["cached_input_tokens"], default=0
        )

        # Parsear contenido
        text = None
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                text = block.text
            elif block.type == "tool_use":
                try:
                    args = (
                        json.loads(block.input)
                        if isinstance(block.input, str)
                        else block.input
                    )
                except (json.JSONDecodeError, TypeError):
                    args = {}

                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=args)
                )

        return CallResponse(
            text=text,
            tool_calls=tool_calls if tool_calls else None,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "cached_input_tokens": cached_input_tokens,
            },
            model=self.model,
        )

    @staticmethod
    def _get_nested(obj: Any, path: str, default: int = 0) -> int:
        """Accede a un campo anidado usando notación punto.

        Ej: "input_tokens_details.cached_tokens" → obj.input_tokens_details.cached_tokens
        """
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return default
        return int(obj) if obj is not None else default


# ===================================================================
# CLIENTE SIMULADO (para testing sin costo)
# ===================================================================


class SimulatedLLMClient:
    """Generador de respuestas ficticias para testing.

    Usa respuestas hardcoded por task_id para las demo_battles.
    Sirve para:
      - PILOT: probar las 4 batallas sin gastar dinero.
      - Testing: validar flujo sin API calls.

    Respeta estructura CallResponse real.
    """

    def __init__(self):
        self.model = "gpt-6-luna"
        self.call_count = 0

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        run_id: str = "",
    ) -> CallResponse:
        """Genera respuesta simulada basada en el último mensaje."""
        self.call_count += 1

        # Extraer task_id del mensaje (si existe)
        last_msg = messages[-1]["content"] if messages else ""
        task_id = self._extract_task_id(last_msg)

        # Respuesta simulada
        wall_start = time.time()
        response = self._simulate_response(task_id, tools is not None)
        wall_elapsed = time.time() - wall_start

        # Emitir evento
        events.emit(
            events.Event(
                type=events.EventType.LLM_CALL_FINISHED,
                run_id=run_id,
                payload={
                    "model": self.model,
                    "input_tokens": response.usage["input_tokens"],
                    "output_tokens": response.usage["output_tokens"],
                    "reasoning_tokens": response.usage["reasoning_tokens"],
                    "cached_input_tokens": response.usage["cached_input_tokens"],
                    "wall_time_sec": wall_elapsed,
                    "has_text": response.text is not None,
                    "n_tool_calls": len(response.tool_calls or []),
                    "simulated": True,
                },
            )
        )

        return response

    def _extract_task_id(self, content: str) -> str:
        """Busca "task_id": "PONENCIA-BATALLA-X" en el contenido."""
        for line in content.split("\n"):
            if "task_id" in line and "PONENCIA" in line:
                # Extrae la task_id
                parts = line.split('"')
                for i, part in enumerate(parts):
                    if part.startswith("PONENCIA"):
                        return part
        return "UNKNOWN"

    def _simulate_response(self, task_id: str, has_tools: bool) -> CallResponse:
        """Respuestas hardcoded por batalla."""
        # Respuestas correctas para demo_battles
        responses: dict[str, str] = {
            "PONENCIA-BATALLA-1": "4",  # Conteo "LA"
            "PONENCIA-BATALLA-2": "3",  # Conteo animales
            "PONENCIA-BATALLA-3": "No",  # Paradoja
            "PONENCIA-BATALLA-4": "B",  # Palabra larga
        }

        text = responses.get(task_id, "No sé")

        # Token simulados realistas
        # El modelo gasta ~46 tokens de razonamiento de 56 output en promedio
        input_tokens = 150  # estimado
        output_tokens = 80  # estimado
        reasoning_tokens = 50  # dentro de output_tokens

        return CallResponse(
            text=text,
            tool_calls=None,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "cached_input_tokens": 0,
            },
            model=self.model,
        )


# ===================================================================
# FACTORY
# ===================================================================


def get_client(mode: str = "live") -> LLMClient | SimulatedLLMClient:
    """Retorna el cliente apropiado según el modo.

    Parámetros
    ----------
    mode
        'live': cliente real (OpenAI API)
        'pilot' o 'benchmark': según haya API key
        'replay': no necesita cliente (solo reproduce eventos guardados)

    Retorna
    -------
    LLMClient | SimulatedLLMClient
    """
    if mode == "replay":
        # REPLAY no hace llamadas reales
        return SimulatedLLMClient()

    if config.api_key_present():
        return LLMClient()
    else:
        # Sin API key: simular
        return SimulatedLLMClient()
