"""
agents/react.py — ReAct: ciclo pensar/actuar/observar.

Arquitectura
-----------
Loop de decisión. En cada iteración:
  1. El LLM recibe el historial (instruction + observaciones previas)
  2. Decide: "respondo la tarea" (texto) o "necesito herramienta" (tool_call)
  3. Si tool_call: ejecuta, agrega resultado al historial, siguiente iteración
  4. Si respuesta: extrae y termina

Respeta presupuesto (15 llamadas, 8,000 tokens, 120 segundos).
Emite eventos en cada paso.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import config
import events
from budget import CallUsage
from llm_client import LLMClient, SimulatedLLMClient
from tools import ToolRegistry

if TYPE_CHECKING:
    from benchmark import Task
    from budget import RunBudget


@dataclass
class ReactResult:
    """Resultado de una ejecución ReAct."""

    answer: str
    n_calls: int
    tokens_used: int
    wall_time_sec: float
    success: bool
    n_tool_calls: int = 0
    error_msg: str = ""


class ReactAgent:
    """Agente ReAct: ciclo reflexión → acción → observación.

    Múltiples llamadas al LLM, decide dinámicamente si necesita herramientas.
    """

    def __init__(
        self,
        client: LLMClient | SimulatedLLMClient,
        tool_registry: ToolRegistry,
    ):
        self.client = client
        self.tools = tool_registry

    def run(
        self,
        task: Task,
        budget: RunBudget,
        run_id: str,
    ) -> ReactResult:
        """Ejecuta ReAct sobre una tarea.

        Parámetros
        ----------
        task
            La tarea a resolver.
        budget
            Presupuesto compartido.
        run_id
            ID de la ejecución.

        Retorna
        -------
        ReactResult
            Respuesta, conteos y estado.
        """
        wall_start = time.time()
        total_tokens = 0
        total_tool_calls = 0
        call_count = 0

        try:
            # Inicializar historial de conversación
            task_view = task.agent_view()
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Resuelve esta tarea:\n\n"
                        + json.dumps(task_view, ensure_ascii=False, indent=2)
                    ),
                }
            ]

            # Loop ReAct (máximo 15 iteraciones = 15 llamadas)
            while call_count < config.MAX_LLM_CALLS:
                # Verificar presupuesto
                if time.time() - wall_start > config.MAX_SECONDS:
                    raise RuntimeError("Timeout (120 segundos)")

                budget.check_before_call()

                # Llamada al LLM (con herramientas disponibles)
                response = self.client.call(
                    messages,
                    tools=self._get_tool_specs(),
                    run_id=run_id,
                )
                call_count += 1
                total_tokens += (
                    response.usage["input_tokens"] + response.usage["output_tokens"]
                )

                # Registrar gasto
                usage = CallUsage(
                    llm_calls=1,
                    input_tokens=response.usage["input_tokens"],
                    output_tokens=response.usage["output_tokens"],
                    cached_input_tokens=response.usage["cached_input_tokens"],
                )
                budget.record_call(usage, run_id=run_id)

                # Caso 1: LLM responde directamente con texto
                if response.text:
                    wall_elapsed = time.time() - wall_start
                    events.emit(
                        events.Event(
                            type=events.EventType.AGENT_FINISHED,
                            run_id=run_id,
                            payload={
                                "architecture": "react",
                                "task_id": task.task_id,
                                "answer": response.text,
                                "n_calls": call_count,
                                "total_tokens": total_tokens,
                                "wall_time_sec": wall_elapsed,
                                "n_tool_calls": total_tool_calls,
                                "success": True,
                            },
                        )
                    )
                    return ReactResult(
                        answer=response.text,
                        n_calls=call_count,
                        tokens_used=total_tokens,
                        wall_time_sec=wall_elapsed,
                        success=True,
                        n_tool_calls=total_tool_calls,
                    )

                # Caso 2: LLM pide herramientas
                if response.tool_calls:
                    for tool_call in response.tool_calls:
                        total_tool_calls += 1

                        # Emitir: herramienta comenzó
                        events.emit(
                            events.Event(
                                type=events.EventType.TOOL_CALL_STARTED,
                                run_id=run_id,
                                payload={
                                    "tool_name": tool_call.name,
                                    "call_id": tool_call.id,
                                },
                            )
                        )

                        # Ejecutar herramienta
                        result, ok = self.tools.call(
                            tool_call.name, tool_call.arguments
                        )

                        # Agregar resultado al historial (success o error)
                        messages.append(
                            {
                                "role": "assistant",
                                "content": f"Llamé {tool_call.name}({json.dumps(tool_call.arguments)})",
                            }
                        )
                        messages.append(
                            {"role": "user", "content": f"Resultado:\n{result}"}
                        )

                    # Siguiente iteración del loop
                    continue

                # Caso 3: Ni texto ni tool_calls → respuesta inválida
                raise ValueError("Respuesta sin texto ni tool_calls")

            # Agotó 15 llamadas sin respuesta
            raise RuntimeError(f"Máximo de llamadas alcanzado ({call_count})")

        except Exception as e:
            wall_elapsed = time.time() - wall_start
            error_msg = str(e)

            return ReactResult(
                answer="",
                n_calls=call_count,
                tokens_used=total_tokens,
                wall_time_sec=wall_elapsed,
                success=False,
                n_tool_calls=total_tool_calls,
                error_msg=error_msg,
            )

    @staticmethod
    def _get_tool_specs() -> list[dict]:
        """Retorna las especificaciones de herramientas en formato OpenAI."""
        # Las 3 herramientas del combate (condición 4)
        return [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evalúa expresiones matemáticas Python seguras",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Expresión matemática (ej: 47*128.50 + 23*215)",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_document",
                    "description": "Lee una sección de un documento disponible",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "doc_id": {
                                "type": "string",
                                "description": "ID del documento (ej: POL-VIA-2026)",
                            },
                            "section": {
                                "type": "string",
                                "description": "Nombre de la sección a leer",
                            },
                        },
                        "required": ["doc_id", "section"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_data",
                    "description": "Consulta un dataset con filtros y agregaciones",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dataset_id": {
                                "type": "string",
                                "description": "ID del dataset (ej: ventas_sucursales)",
                            },
                            "filters": {
                                "type": "object",
                                "description": "Condiciones: {columna: valor} o {columna: [valores]}",
                            },
                            "group_by": {
                                "type": "array",
                                "description": "Columnas para agrupar",
                                "items": {"type": "string"},
                            },
                            "aggregations": {
                                "type": "object",
                                "description": "Agregaciones: {columna: ['sum', 'count', ...]}",
                            },
                        },
                        "required": ["dataset_id"],
                    },
                },
            },
        ]
