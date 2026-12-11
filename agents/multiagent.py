"""
agents/multiagent.py — Multiagent: planner + executor + verifier (1 presupuesto compartido).

Arquitectura
-----------
Tres roles que colaboran con UN SOLO presupuesto (15 llamadas, 8,000 tokens, 120 seg):

  1. PLANNER   → Genera plan explícito (1 LLM call típicamente)
  2. EXECUTOR  → Ejecuta pasos del plan con herramientas (múltiples calls)
  3. VERIFIER  → Valida respuesta (1 LLM call)
                 Si es incorrecta → pide corrección → vuelve a EXECUTOR

Reintentos limitados: máximo 2 intentos de corrección.
Presupuesto compartido: si EXECUTOR agota tokens, VERIFIER no puede ejecutar.

Respeta los 9 límites del combate igual que el resto.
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
class MultiagentResult:
    """Resultado de una ejecución Multiagent."""

    answer: str
    n_calls: int
    tokens_used: int
    wall_time_sec: float
    success: bool
    n_tool_calls: int = 0
    n_verification_rounds: int = 0
    error_msg: str = ""


class MultiagentAgent:
    """Agente Multiagent: 3 roles, 1 presupuesto compartido.

    Planner genera → Executor ejecuta → Verifier valida.
    Si Verifier rechaza, Executor reintenta (limitado a 2 ciclos).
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
    ) -> MultiagentResult:
        """Ejecuta Multiagent sobre una tarea.

        Parámetros
        ----------
        task
            La tarea a resolver.
        budget
            Presupuesto compartido (los 3 roles comparten 15 calls, 8000 tokens, 120 seg).
        run_id
            ID de la ejecución.

        Retorna
        -------
        MultiagentResult
            Respuesta, conteos y estado.
        """
        wall_start = time.time()
        total_tokens = 0
        total_tool_calls = 0
        call_count = 0
        verification_rounds = 0

        try:
            task_view = task.agent_view()

            # ===================================================================
            # PHASE 1: PLANNER (típicamente 1 call)
            # ===================================================================
            if time.time() - wall_start > config.MAX_SECONDS:
                raise RuntimeError("Timeout (120 segundos)")

            budget.check_before_call()

            plan_messages = [
                {
                    "role": "user",
                    "content": (
                        "Eres el PLANNER de un equipo multiagente. "
                        "Genera un plan claro (máximo 5 pasos) para resolver:\n\n"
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
            usage = CallUsage(
                llm_calls=1,
                input_tokens=plan_response.usage["input_tokens"],
                output_tokens=plan_response.usage["output_tokens"],
                cached_input_tokens=plan_response.usage["cached_input_tokens"],
            )
            budget.record_call(usage, run_id=run_id)

            plan_text = plan_response.text or ""

            # ===================================================================
            # PHASE 2: EXECUTOR + VERIFIER LOOP (máximo 2 ciclos)
            # ===================================================================
            for verification_attempt in range(2):
                verification_rounds += 1

                # --- EXECUTOR: ejecuta el plan ---
                if time.time() - wall_start > config.MAX_SECONDS:
                    raise RuntimeError("Timeout (120 segundos)")

                budget.check_before_call()

                exec_prompt = (
                    "Eres el EXECUTOR de un equipo multiagente. "
                    "Ejecuta este plan usando las herramientas disponibles:\n\n"
                    f"PLAN:\n{plan_text}\n\n"
                    "TAREA:\n"
                    + json.dumps(task_view, ensure_ascii=False, indent=2)
                )

                if verification_attempt > 0:
                    exec_prompt += (
                        "\n\n⚠️ IMPORTANTE: El VERIFIER rechazó la respuesta anterior. "
                        "Intenta de nuevo con un enfoque diferente o más cuidadoso."
                    )

                exec_messages = [{"role": "user", "content": exec_prompt}]

                answer = None
                while call_count < config.MAX_LLM_CALLS:
                    if time.time() - wall_start > config.MAX_SECONDS:
                        raise RuntimeError("Timeout (120 segundos)")

                    budget.check_before_call()

                    exec_response = self.client.call(
                        exec_messages, tools=self._get_tool_specs(), run_id=run_id
                    )
                    call_count += 1
                    total_tokens += (
                        exec_response.usage["input_tokens"]
                        + exec_response.usage["output_tokens"]
                    )
                    usage = CallUsage(
                        llm_calls=1,
                        input_tokens=exec_response.usage["input_tokens"],
                        output_tokens=exec_response.usage["output_tokens"],
                        cached_input_tokens=exec_response.usage["cached_input_tokens"],
                    )
                    budget.record_call(usage, run_id=run_id)

                    # Si hay respuesta
                    if exec_response.text:
                        answer = exec_response.text
                        break

                    # Si hay tool_calls
                    if exec_response.tool_calls:
                        for tool_call in exec_response.tool_calls:
                            total_tool_calls += 1

                            events.emit(
                                events.Event(
                                    type=events.EventType.TOOL_CALL_STARTED,
                                    run_id=run_id,
                                    payload={
                                        "tool_name": tool_call.name,
                                        "call_id": tool_call.id,
                                        "role": "executor",
                                    },
                                )
                            )

                        # Ejecutar herramienta
                        result, ok = self.tools.call(
                            tool_call.name, tool_call.arguments
                        )

                        # Agregar resultado al historial
                        exec_messages.append(
                            {
                                "role": "assistant",
                                "content": f"Llamé {tool_call.name}({json.dumps(tool_call.arguments)})",
                            }
                        )
                        exec_messages.append(
                            {"role": "user", "content": f"Resultado:\n{result}"}
                        )
                        continue

                    # Ni texto ni tool_calls
                    raise ValueError("EXECUTOR: Respuesta sin texto ni tool_calls")

                if not answer:
                    raise RuntimeError("EXECUTOR: No se obtuvo respuesta")

                # --- VERIFIER: valida la respuesta ---
                if time.time() - wall_start > config.MAX_SECONDS:
                    raise RuntimeError("Timeout (120 segundos)")

                budget.check_before_call()

                verify_prompt = (
                    "Eres el VERIFIER de un equipo multiagente. "
                    "Evalúa si esta respuesta es correcta:\n\n"
                    "RESPUESTA PROPUESTA:\n"
                    f"{answer}\n\n"
                    "TAREA ORIGINAL:\n"
                    + json.dumps(task_view, ensure_ascii=False, indent=2)
                    + "\n\nResponde ÚNICAMENTE con 'CORRECTO' o 'INCORRECTO'."
                )

                verify_response = self.client.call(
                    [{"role": "user", "content": verify_prompt}],
                    tools=None,
                    run_id=run_id,
                )
                call_count += 1
                total_tokens += (
                    verify_response.usage["input_tokens"]
                    + verify_response.usage["output_tokens"]
                )
                usage = CallUsage(
                    llm_calls=1,
                    input_tokens=verify_response.usage["input_tokens"],
                    output_tokens=verify_response.usage["output_tokens"],
                    cached_input_tokens=verify_response.usage["cached_input_tokens"],
                )
                budget.record_call(usage, run_id=run_id)

                verify_text = (verify_response.text or "").lower()

                # Si VERIFIER dice "CORRECTO", termina
                if "correcto" in verify_text:
                    wall_elapsed = time.time() - wall_start
                    return MultiagentResult(
                        answer=answer,
                        n_calls=call_count,
                        tokens_used=total_tokens,
                        wall_time_sec=wall_elapsed,
                        success=True,
                        n_tool_calls=total_tool_calls,
                        n_verification_rounds=verification_rounds,
                    )

                # Si VERIFIER dice "INCORRECTO" y aún hay intentos, loop continúa
                # (vuelve a EXECUTOR con el mismo plan)

            # Agotó 2 ciclos de verification sin "CORRECTO"
            raise RuntimeError(
                "VERIFIER rechazó la respuesta después de 2 intentos de corrección"
            )

        except Exception as e:
            wall_elapsed = time.time() - wall_start
            error_msg = str(e)

            return MultiagentResult(
                answer="",
                n_calls=call_count,
                tokens_used=total_tokens,
                wall_time_sec=wall_elapsed,
                success=False,
                n_tool_calls=total_tool_calls,
                n_verification_rounds=verification_rounds,
                error_msg=error_msg,
            )

    @staticmethod
    def _get_tool_specs() -> list[dict]:
        """Especificaciones de herramientas en formato OpenAI."""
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
