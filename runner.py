"""
runner.py — Orquesta las 4 batallas de demo contra los 4 agentes.

Modo PILOT: ejecuta las 4 batallas × 4 arquitecturas = 16 combates.
Muestra resultados, ganadores y estadísticas por batalla.
"""

import json
import time
from dataclasses import dataclass
from typing import Any

import config
import demo_battles
import evaluator
import events
import llm_client
from agents.baseline import BaselineAgent
from agents.multiagent import MultiagentAgent
from agents.plan_execute import PlanExecuteAgent
from agents.react import ReactAgent
from budget import RunBudget
from tools import ToolRegistry


@dataclass
class BattleResult:
    """Resultado de una batalla (1 agente vs 1 tarea)."""

    architecture: str
    task_id: str
    answer: str
    n_calls: int
    tokens_used: int
    wall_time_sec: float
    is_correct: bool
    cost_usd: float
    success: bool
    error_msg: str = ""


def run_demo():
    """Ejecuta las 4 batallas en modo PILOT (sin gastar crédito real).

    Retorna
    -------
    dict[str, dict[str, BattleResult]]
        Resultados por tarea y arquitectura.
    """
    print("\n" + "=" * 70)
    print("🏟️  ARENA DE AGENTES - DEMO PONENCIA (PyDay Lima 2026)")
    print("=" * 70 + "\n")

    # Cargar cliente (simulado si no hay API key)
    client = llm_client.get_client(mode="pilot")
    has_real_api = isinstance(client, llm_client.LLMClient)
    print(f"Cliente: {'OpenAI API real' if has_real_api else 'Simulado (sin API cost)'}")
    print(f"Modelo: gpt-6-luna")
    print(f"Reasoning effort: low")
    print(f"Presupuesto por ejecución: 15 calls, 8,000 tokens, 120 seg\n")

    # Cargar herramientas
    tool_registry = ToolRegistry()

    # Cargar agentes
    agents = {
        "Baseline": BaselineAgent(client),
        "ReAct": ReactAgent(client, tool_registry),
        "Plan-Execute": PlanExecuteAgent(client, tool_registry),
        "Multiagent": MultiagentAgent(client, tool_registry),
    }

    # Cargar batallas
    battles = demo_battles.DEMO_BATTLES

    # Ejecutar combates
    print(f"Ejecutando {len(battles)} batallas × {len(agents)} arquitecturas...")
    print(f"Total: {len(battles) * len(agents)} combates\n")

    results: dict[str, dict[str, BattleResult]] = {}
    for battle_idx, battle in enumerate(battles, 1):
        print(f"[Batalla {battle_idx}/{len(battles)}] {battle.task_id}")
        results[battle.task_id] = {}

        for arch_name, agent in agents.items():
            # Crear presupuesto nuevo para esta ejecución
            budget = RunBudget()
            budget.start()

            run_id = f"{battle.task_id}_{arch_name}"

            try:
                # Ejecutar agente
                agent_result = agent.run(battle, budget, run_id)

                # Evaluar respuesta
                eval_result = evaluator.evaluate(
                    expected=battle.solution.expected,
                    actual=agent_result.answer,
                    method=battle.solution.method,
                    tolerance=battle.solution.tolerance,
                    task_id=battle.task_id,
                    run_id=run_id,
                )

                # Calcular costo USD
                cost_usd = config.call_cost_usd(
                    input_tokens=0,  # Aproximación: calcular desde agent_result
                    output_tokens=agent_result.tokens_used,
                )

                # Guardar resultado
                result = BattleResult(
                    architecture=arch_name,
                    task_id=battle.task_id,
                    answer=agent_result.answer,
                    n_calls=agent_result.n_calls,
                    tokens_used=agent_result.tokens_used,
                    wall_time_sec=agent_result.wall_time_sec,
                    is_correct=eval_result.is_correct,
                    cost_usd=cost_usd,
                    success=agent_result.success,
                    error_msg=agent_result.error_msg,
                )
                results[battle.task_id][arch_name] = result

                # Mostrar resultado inline
                status = "✅" if result.is_correct else "❌"
                print(
                    f"  {status} {arch_name:14} | {result.n_calls:2} calls, {result.tokens_used:5} tokens, {result.wall_time_sec:5.2f}s"
                )

            except Exception as e:
                # Error en ejecución
                result = BattleResult(
                    architecture=arch_name,
                    task_id=battle.task_id,
                    answer="",
                    n_calls=0,
                    tokens_used=0,
                    wall_time_sec=0,
                    is_correct=False,
                    cost_usd=0,
                    success=False,
                    error_msg=str(e),
                )
                results[battle.task_id][arch_name] = result
                print(f"  ❌ {arch_name:14} | ERROR: {str(e)[:40]}")

        print()

    # Comparación y ganadores
    print("=" * 70)
    print("📊 COMPARACIÓN Y GANADORES")
    print("=" * 70 + "\n")

    for battle in battles:
        task_id = battle.task_id
        battle_results = results[task_id]

        print(f"🏆 {task_id}")
        print(f"   Pregunta: {battle.instruction[:60]}...")
        print(f"   Respuesta correcta: {battle.solution.expected}\n")

        # Tabla de resultados
        for arch_name in agents.keys():
            result = battle_results.get(arch_name)
            if not result:
                continue

            status = "✅ CORRECTO" if result.is_correct else "❌ INCORRECTO"
            print(
                f"   {arch_name:14} | {status:14} | {result.n_calls:2} calls, "
                f"{result.tokens_used:5} tokens, {result.wall_time_sec:5.2f}s, ${result.cost_usd:.6f}"
            )

        # Ganador de la batalla
        correct_agents = [
            (name, r) for name, r in battle_results.items() if r.is_correct
        ]

        if correct_agents:
            # Si hay múltiples correctos, ganador es el más rápido (menos tiempo)
            winner_name, winner_result = min(correct_agents, key=lambda x: x[1].wall_time_sec)
            print(f"\n   🥇 GANADOR: {winner_name} ({winner_result.wall_time_sec:.2f}s)\n")
        else:
            print(f"\n   ⚠️  Ningún agente respondió correctamente\n")

    # Estadísticas globales
    print("=" * 70)
    print("📈 ESTADÍSTICAS GLOBALES")
    print("=" * 70 + "\n")

    for arch_name in agents.keys():
        correct_count = sum(
            1
            for battle_results in results.values()
            if battle_results[arch_name].is_correct
        )
        total_calls = sum(
            battle_results[arch_name].n_calls for battle_results in results.values()
        )
        total_tokens = sum(
            battle_results[arch_name].tokens_used for battle_results in results.values()
        )
        total_time = sum(
            battle_results[arch_name].wall_time_sec for battle_results in results.values()
        )
        total_cost = sum(
            battle_results[arch_name].cost_usd for battle_results in results.values()
        )

        accuracy_pct = (correct_count / len(battles)) * 100

        print(f"{arch_name:14}")
        print(
            f"  Exactitud: {correct_count}/{len(battles)} ({accuracy_pct:.0f}%)"
        )
        print(f"  Llamadas: {total_calls} (promedio: {total_calls/len(battles):.1f})")
        print(f"  Tokens: {total_tokens} (promedio: {total_tokens/len(battles):.0f})")
        print(f"  Tiempo: {total_time:.2f}s (promedio: {total_time/len(battles):.2f}s)")
        print(f"  Costo: ${total_cost:.6f}\n")

    print("=" * 70)
    print("✨ Conclusión")
    print("=" * 70)
    print("""
No hay un ganador universal. Cada arquitectura es mejor en algo diferente:

  • Baseline  → Rápido y barato, pero arriesgado cuando hay lógica compleja.
  • ReAct     → Reflexivo, pero consume más tokens replanificando constantemente.
  • Plan      → Equilibrado, planifica una sola vez, ejecuta eficientemente.
  • Multiagent→ Seguro, verifica antes de terminar, pero usa más llamadas.

La pregunta correcta no es "¿Cuál es mejor?"
La pregunta correcta es: "¿Cuál es mejor PARA QUÉ?"
    """)

    return results


if __name__ == "__main__":
    try:
        results = run_demo()
    except KeyboardInterrupt:
        print("\n\n⏸️  Interrumpido por el usuario")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
