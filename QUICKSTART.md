# Quickstart — Arena de Agentes (Demo Ponencia PyDay Lima 2026)

## Instalación (una sola vez)

```powershell
# 1. Crear entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar API key (opcional)
Copy-Item .env.example .env
# Abre .env y pega tu clave de OpenAI si tienes

# 4. Verificar que todo funciona
python -m pytest
```

## Ejecutar la Demo (PILOT mode)

```powershell
# Activa el entorno si no lo está
.\.venv\Scripts\Activate.ps1

# Ejecuta la demo
python runner.py
```

**¿Qué pasa?**

1. Se ejecutan las **4 batallas** de demo contra los **4 agentes**
2. Cada combate se muestra en tiempo real con:
   - ✅ si es correcto / ❌ si es incorrecto
   - Número de llamadas LLM usadas
   - Tokens consumidos
   - Tiempo de ejecución

3. Al final: **comparación y ganadores** por batalla

4. Estadísticas globales de cada arquitectura

---

## Las 4 Batallas

| # | Pregunta | Respuesta correcta | Ganador esperado |
|---|---|---|---|
| 1 | Conteo de palabra "LA" en frase | 4 | Multiagent |
| 2 | Cuántos animales en frase | 3 | Plan-Execute |
| 3 | ¿Es posible paradoja lógica? | No | Multiagent |
| 4 | Palabra más larga | B | Baseline |

---

## Modos de Operación

### PILOT (lo que ejecuta `python runner.py`)

- 4 batallas × 4 arquitecturas = **16 combates**
- Simulado (sin API cost) si no tienes clave OpenAI
- Real (con API) si tienes clave en `.env`
- Presupuesto: 15 calls, 8,000 tokens, 120 seg **por combate**

### LIVE (ejecución futura)

```python
# Ejecutaría 1 sola batalla contra 1 agente, en vivo
# No implementado aún en el quickstart
```

### BENCHMARK (ejecución futura)

```python
# Ejecutaría las 30 tareas × 4 arquitecturas = 1,200 ejecuciones
# No implementado aún en el quickstart
```

---

## Interpretando los Resultados

```
✅ CORRECTO    → el agente respondió bien
❌ INCORRECTO  → el agente se equivocó

Tokens: suma de entrada + salida en TODAS las llamadas
Tiempo: wall-clock en segundos (incluye latencia de red si es API real)
Calls: número de llamadas al LLM que hizo
```

---

## Estructura de Archivos

```
F:\REPO\py-day\
├── runner.py                 ← EJECUTA ESTO para la demo
├── demo_battles.py           ← Las 4 preguntas de la ponencia
├── agents/
│   ├── baseline.py           ← Control (1 call, sin herramientas)
│   ├── react.py              ← Loop reflexivo
│   ├── plan_execute.py       ← Plan una vez, ejecuta secuencial
│   └── multiagent.py         ← 3 roles, 1 presupuesto
├── llm_client.py             ← Cliente OpenAI (real + simulado)
├── evaluator.py              ← Juez (compara respuestas)
├── benchmark.py              ← 30 tareas (+ las 4 de demo)
├── tools.py                  ← 3 herramientas (calculator, read_document, query_data)
├── config.py                 ← Configuración (límites, precios, etc)
├── budget.py                 ← Control de presupuesto por ejecución
├── events.py                 ← Bus de eventos
├── spend_ledger.py           ← Control de gasto USD global
└── .env                      ← Tu clave OpenAI (no versionado)
```

---

## Troubleshooting

### "No se encuentra el módulo XYZ"

Asegúrate de haber activado el venv:
```powershell
.\.venv\Scripts\Activate.ps1
```

### "openai no está instalado"

```powershell
pip install openai
```

### "TypeError: __init__() missing required argument..."

Probablemente un cambio en la API interna. Abre un issue.

### Quiero ver el código de Baseline, ReAct, etc.

Están en `agents/` — cada uno es un archivo `.py` limpio y comentado.

---

## Mensaje de la Ponencia

```
Mismo cerebro, distintas estrategias.
No queremos solo saber quién gana,
sino entender por qué gana y a qué costo.

No hay un ganador universal.
Hay mejor PARA QUÉ.
```

---

¿Preguntas? Revisa el [README.md](README.md) para contexto técnico.
