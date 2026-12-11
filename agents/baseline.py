"""
agents/baseline.py — Baseline: control experimental (1 llamada, sin herramientas).

Arquitectura
-----------
Recibe una tarea, hace UNA sola llamada al LLM con el instruction,
extrae la respuesta y la retorna. Sin herramientas, sin bucles.

Propósito
---------
Control de línea base. No mide "arquitectura sola" sino "herramientas +
arquitectura". Permite cuantificar el efecto conjunto.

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

if TYPE_CHECKING:
    from benchmark import Task
    from budget import RunBudget


@dataclass
class BaselineResult:
    """Resultado de una ejecución Baseline."""

    answer: str
    n_calls: int
    tokens_used: int
    wall_time_sec: float
    success: bool
    error_msg: str = ""


class BaselineAgent:
    """Agente Baseline: solo pregunta y responde.

    Sin herramientas, sin bucles, una sola llamada.
    """

    def __init__(self, client: LLMClient | SimulatedLLMClient):
        self.client = client

    def run(
        self,
        task: Task,
        budget: RunBudget,
        run_id: str,
    ) -> BaselineResult:
        """Ejecuta Baseline sobre una tarea.

        Parámetros
        ----------
        task
            La tarea a resolver.
        budget
            Presupuesto compartido (llamadas, tokens, tiempo).
        run_id
            ID de la ejecución (para eventos).

        Retorna
        -------
        BaselineResult
            Respuesta, conteos y estado.

        Lanza
        -----
        budget.BudgetExceeded
            Si se agota presupuesto.
        Exception
            Si falla la llamada LLM.
        """
        wall_start = time.time()

        try:
            # 1. Preparar mensaje para el LLM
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

            # 2. Verificar presupuesto ANTES de llamar
            budget.check_before_call()

            # 3. Hacer la única llamada al LLM (sin herramientas)
            response = self.client.call(messages, tools=None, run_id=run_id)

            # 4. Registrar gasto de tokens y llamadas
            usage = CallUsage(
                llm_calls=1,
                input_tokens=response.usage["input_tokens"],
                output_tokens=response.usage["output_tokens"],
                cached_input_tokens=response.usage["cached_input_tokens"],
            )
            budget.record_call(usage, run_id=run_id)

            # 5. Extraer respuesta
            answer = response.text or ""

            # 6. Retornar resultado
            wall_elapsed = time.time() - wall_start
            total_tokens = (
                response.usage["input_tokens"] + response.usage["output_tokens"]
            )

            return BaselineResult(
                answer=answer,
                n_calls=1,
                tokens_used=total_tokens,
                wall_time_sec=wall_elapsed,
                success=True,
            )

        except Exception as e:
            # Manejar error
            wall_elapsed = time.time() - wall_start
            error_msg = str(e)

            return BaselineResult(
                answer="",
                n_calls=1,
                tokens_used=0,
                wall_time_sec=wall_elapsed,
                success=False,
                error_msg=error_msg,
            )
