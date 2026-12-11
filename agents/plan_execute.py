"""
agents/plan_execute.py — Plan-and-Execute: plan explícito, ejecución sin replan.

Arquitectura
-----------
Dos fases:
  1. PLANIFICACIÓN: 1 llamada LLM → genera plan explícito
  2. EJECUCIÓN: Ejecuta pasos del plan secuencialmente, sin replanning

Diferencia con ReAct:
  ReAct replanifica en cada paso (costoso).
  Plan-Execute planifica una vez (eficiente pero menos flexible).

Respeta presupuesto (15 llamadas, 8,000 tokens, 120 segundos).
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
class PlanExecuteResult:
    """Resultado de una ejecución Plan-and-Execute."""

    answer: str
    n_calls: int
    tokens_used: int
    wall_time_sec: float
    success: bool
    n_tool_calls: int = 0
    error_msg: str = ""


class PlanExecuteAgent:
    """Agente Plan-and-Execute: plan explícito, ejecución secuencial.

    Genera un plan una sola vez, luego lo ejecuta sin replanning.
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
    ) -> PlanExecuteResult:
        """Ejecuta Plan-and-Execute sobre una tarea.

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
        PlanExecuteResult
            Respuesta, conteos y estado.
        """
        wall_start = time.time()
        total_tokens = 0
        total_tool_calls = 0
        call_count = 0

        try:
            task_view = task.agent_view()

            # ===================================================================
            # FASE 1: PLANIFICACIÓN (1 llamada)
            # ===================================================================
            if time.time() - wall_start > config.MAX_SECONDS:
                raise RuntimeError("Timeout (120 segundos)")

            budget.check_before_call()

            plan_messages = [
                {
                    "role": "user",
                    "content": (
                        "Genera un plan claro y estructurado (máximo 5 pasos) para "
                        "resolver esta tarea. Sé específico y directo.\n\n"
                        + json.dumps(task_view, ensure_ascii=False, indent=2)
                    ),
                }
            ]

            plan_response = self.client.call(
                plan_messages, tools=None, run_id=run_id
            )
            call_count += 1
            total_tokens += (
                plan_response.usage["input_tokens"]
                + plan_response.usage["output_tokens"]
            )

            # Registrar gasto de planificación
            usage = CallUsage(
                llm_calls=1,
                input_tokens=plan_response.usage["input_tokens"],
                output_tokens=plan_response.usage["output_tokens"],
                cached_input_tokens=plan_response.usage["cached_input_tokens"],
            )
            budget.record_call(usage, run_id=run_id)

            plan_text = plan_response.text or ""

            # ===================================================================
            # FASE 2: EJECUCIÓN (múltiples llamadas, sin replan)
            # ===================================================================
            # Historial incluye el plan como contexto
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Resuelve esta tarea siguiendo el plan generado.\n\n"
                        f"PLAN:\n{plan_text}\n\n"
                        "TAREA:\n"
                        + json.dumps(task_view, ensure_ascii=False, indent=2)
                    ),
                }
            ]

            while call_count < config.MAX_LLM_CALLS:
                # Verificar presupuesto
                if time.time() - wall_start > config.MAX_SECONDS:
                    raise RuntimeError("Timeout (120 segundos)")

                budget.check_before_call()

                # Llamada LLM para ejecución (con herramientas)
                exec_response = self.client.call(
                    messages, tools=self._get_tool_specs(), run_id=run_id
                )
                call_count += 1
                total_tokens += (
                    exec_response.usage["input_tokens"]
                    + exec_response.usage["output_tokens"]
                )

                # Registrar gasto
                usage = CallUsage(
                    llm_calls=1,
                    input_tokens=exec_response.usage["input_tokens"],
                    output_tokens=exec_response.usage["output_tokens"],
                    cached_input_tokens=exec_response.usage["cached_input_tokens"],
                )
                budget.record_call(usage, run_id=run_id)

                # Caso 1: LLM responde directamente
                if exec_response.text:
                    wall_elapsed = time.time() - wall_start
                    return PlanExecuteResult(
                        answer=exec_response.text,
                        n_calls=call_count,
                        tokens_used=total_tokens,
                        wall_time_sec=wall_elapsed,
                        success=True,
                        n_tool_calls=total_tool_calls,
                    )

                # Caso 2: LLM pide herramientas
                if exec_response.tool_calls:
                    for tool_call in exec_response.tool_calls:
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

                    # Siguiente iteración (sin replanning)
                    continue

                # Caso 3: Ni texto ni tool_calls
                raise ValueError("Respuesta sin texto ni tool_calls")

            # Agotó 15 llamadas
            raise RuntimeError(f"Máximo de llamadas alcanzado ({call_count})")

        except Exception as e:
            wall_elapsed = time.time() - wall_start
            error_msg = str(e)

            return PlanExecuteResult(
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
        """Retorna especificaciones de herramientas en formato OpenAI."""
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
