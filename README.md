# Arena de Agentes

Ponencia de cierre de **PyDay Lima 2026**.

> Mismo cerebro, distintas estrategias. No queremos solo saber quién gana,
> sino entender **por qué** gana y **a qué costo**.

Cuatro arquitecturas de agente compiten sobre el mismo modelo, las mismas
herramientas, las mismas tareas y el mismo presupuesto. Cualquier diferencia
de desempeño se atribuye a la arquitectura, no al modelo ni a la plataforma.

---

## Estado del proyecto

Se construye pieza por pieza, decidiendo cada una antes de pasar a la
siguiente.

Se construye pieza por pieza. **El motor se termina y se valida antes de
integrar la interfaz.**

### Motor experimental

| Pieza | Archivo | Estado |
|---|---|---|
| Datos sintéticos congelados | `data/*.csv` | ✅ listo |
| Las 30 tareas y sus respuestas | `benchmark.py` | ✅ listo, **en revisión** |
| Reglas, límites, precios, regla de decisión | `config.py` | ✅ listo |
| Flujo de eventos (contrato con la TUI) | `events.py` | ✅ listo |
| Presupuesto por ejecución | `budget.py` | ✅ listo |
| Controlador global de gasto | `spend_ledger.py` | ✅ listo |
| Las tres herramientas | `tools.py` | ✅ listo |
| El juez determinista | `evaluator.py` | ⬜ pendiente |
| Cliente del modelo (+ cliente simulado) | `llm_client.py` | ⬜ pendiente |
| Los cuatro competidores | `agents/` | ⬜ pendiente |
| Runner, modos y reanudación | `runner.py` | ⬜ pendiente |
| Análisis estadístico | `statistical_analysis.py` | ⬜ pendiente |

### Interfaz de terminal

| Pieza | Archivo | Estado |
|---|---|---|
| Punto de entrada único | `arena.py` | ⬜ pendiente |
| Las seis pantallas | `tui/` | ⬜ pendiente |
| Diagramas de arquitectura | `diagrams.py` | ⬜ pendiente |

### Validación

802 tests pasan.

```powershell
python -m pytest
```

Cubren: la grilla 5×3×2 del diseño, el recálculo independiente de las 30
respuestas, el aislamiento de respuestas, la coherencia de la
configuración, la aritmética de costos, el rechazo de cadenas de
razonamiento privado, el presupuesto compartido del multiagente, la
persistencia del tope de gasto, la seguridad de `calculator` frente a 25
vectores de escape, y que cada tarea sea **resoluble** con las tres
herramientas disponibles.

### Lo verificado contra la API real

Sondeo del **2026-12-10** con `gpt-6-luna`. Costo: $0.0000474, asentado en
el ledger como `mode=probe`.

| Qué | Resultado |
|---|---|
| `gpt-6-luna` existe en la cuenta | ✅ sí |
| Responses API + function calling | ✅ `function_call` con `name`, `arguments`, `call_id` |
| `reasoning: {effort: low}` | ✅ aceptado |
| `temperature` | ❌ **rechazado** (`400 Unsupported parameter`) → condición 2 resuelta |
| `total_tokens == input + output` | ✅ confirmado (razonamiento va dentro de salida) |

Dos hallazgos que afectan el diseño:

- **Sobrecarga de razonamiento.** Con `effort=low`, una pregunta trivial
  consumió 46 de 56 tokens de salida en razonamiento. Proyectado sobre un
  bucle ReAct, el techo de 8,000 muerde hacia el golpe 6–7 de 15: la
  condición 6 es la vinculante. Decisión tomada con esos datos a la vista:
  **se mantiene entrada + salida.**
- **`cache_write_tokens` no está en nuestra tabla de precios.** Es una
  dimensión real que reporta el modelo, con buckets de TTL. Dio 0 en los
  sondeos. No se inventó un precio: el hueco está declarado en
  `config.PRICE_CACHE_WRITE_PER_M = None`. Si en el benchmark aparece
  distinto de cero, **el costo reportado es una cota inferior y hay que
  decirlo así.**

> Más allá de ese sondeo, **no se ha corrido ninguna arquitectura contra la
> API**. Nada aquí afirma que los cuatro competidores hayan sido probados
> end to end.

---

## Puesta en marcha

```powershell
# 1. Entorno
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Tu clave de OpenAI (opcional, funciona sin ella)
Copy-Item .env.example .env
#    Abre .env y pega tu clave en OPENAI_API_KEY.
#    .env está en .gitignore: no se sube al repositorio.

# 3. Datos sintéticos (ya versionados; solo si faltaran)
python data/make_datasets.py

# 4. Verificar que todo corre
python -m pytest
python config.py           # valida límites, precios y regla de decisión
python benchmark.py        # imprime la grilla del diseño

# 5. EJECUTAR LA DEMO PONENCIA (PILOT mode)
python runner.py

# 6. (Futuro) Arrancar la Arena interactiva
python arena.py
```

> **Nunca pongas la clave en el código ni en el notebook.** Se lee de `.env`
> mediante `python-dotenv`. El único archivo con nombre de clave que se
> versiona es `.env.example`, y va vacío.

### PILOT mode (Demo para la ponencia)

```powershell
python runner.py
```

Ejecuta las **4 batallas de demostración** contra los **4 agentes**:

- ✅ Baseline (1 call, control experimental)
- ✅ ReAct (loop reflexivo)
- ✅ Plan-and-Execute (plan una vez, ejecuta secuencial)
- ✅ Multiagent (3 roles, 1 presupuesto compartido, verifica)

**Resultado:** tabla con ganadores, estadísticas, costos USD.

**Presupuesto:** 15 calls, 8,000 tokens, 120 seg **por combate**.

**API:** real si tienes clave en `.env`, simulado si no.

Ver [QUICKSTART.md](QUICKSTART.md) para más detalles.

---

## Los cuatro competidores

| | Arquitectura | Qué hace | Herramientas |
|---|---|---|---|
| 1 | **Baseline** | Una sola llamada, sin herramientas. Control experimental. | ninguna |
| 2 | **ReAct** | Ciclo pensar / actuar / observar. Decide paso a paso. | las tres |
| 3 | **Plan-and-Execute** | Plan explícito primero, ejecución secuencial después. Sin replanificación global. | las tres |
| 4 | **Multiagente** | Planificador, ejecutor y verificador. El verificador puede pedir correcciones. | las tres |

Los tres roles del multiagente comparten **un solo** presupuesto: no reciben
tres. Los límites son techos globales por ejecución, no cuotas por rol.

Baseline no mide "la arquitectura sola": al no tener herramientas, la
comparación contra los agentes mide el efecto **conjunto** de
herramientas + orquestación. Está dicho así a propósito.

---

## Las nueve condiciones del combate

1. **Cerebro** — `gpt-6-luna` para los cuatro competidores y los tres roles.
2. **Temperamento** — reasoning effort `low`. Si `temperature` es
   incompatible con el modelo, se omite y se deja registrado.
3. **Terreno** — Python. Código en VS Code, ejecución en Colab o laptop.
4. **Armas** — tres herramientas idénticas para los agentes. Baseline ninguna.
5. **Golpes** — máximo 15 llamadas al LLM por ejecución.
6. **Energía** — máximo 8,000 tokens acumulados por ejecución.
7. **Round** — máximo 120 segundos por ejecución.
8. **Rival** — mismas tareas, mismos datos, mismas instrucciones.
9. **Juez** — evaluación automatizada y determinista en Python.

---

## El benchmark

5 categorías × 3 dificultades × 2 variantes = **30 tareas**.
10 repeticiones × 4 competidores = **1,200 ejecuciones**.

| Categoría | Prefijo | Herramienta principal |
|---|---|---|
| Razonamiento matemático | `MATH-*` | `calculator` |
| Comprensión documental | `DOC-*` | `read_document` |
| Análisis de datos | `DATA-*` | `query_data` |
| Problemas multietapa | `MULTI-*` | combinación |
| Información contradictoria | `CONTRA-*` | `read_document` (+ datos) |

Lo que limita la generalización es el **número de tareas**, no el de
repeticiones. Por eso 30 × 10 y no 15 × 30.

### Las respuestas correctas no llegan al modelo

Viven en `Task.solution`. Lo único que cruza hacia el LLM es
`Task.agent_view()`, que lleva instrucción, formato esperado y un catálogo
de *metadatos* (ids de documentos, nombres de secciones, nombres de
columnas) — nunca contenido ni valores.

El verificador interno del multiagente recibe exactamente el mismo payload
que el resto: no tiene acceso privilegiado.

`tests/test_answer_isolation.py` convierte esa regla en un invariante
ejecutable, para que no dependa de la disciplina de quien escriba el
siguiente agente.

### Procedencia de las respuestas

Ninguna respuesta se escribió "a ojo". `tests/test_benchmark_answers.py`
recalcula las 30 desde cero: la aritmética con operaciones de Python, las
de datos con Pandas sobre los CSV congelados, y además verifica que las
cifras que sustentan cada respuesta documental **aparezcan textualmente en
el documento**.

Los datasets están congelados en `data/*.csv` y versionados. Si alguien los
regenera con `--force`, los tests fallan de inmediato en vez de dejar
respuestas desincronizadas en silencio.

---

## La Arena (TUI)

Una aplicación interactiva de terminal con **Textual + Rich**. Estética de
videojuego arcade de combate, sin sacrificar legibilidad ni rigor.

```powershell
python arena.py
```

### Las seis pantallas

| | Pantalla | Qué hace |
|---|---|---|
| 1 | **Welcome to the Arena** | Bienvenida animada |
| 2 | **Choose your Fighter** | Los cuatro competidores y selección |
| 3 | **Select your Challenge** | Categoría, tarea y dificultad |
| 4 | **Fight** | Cuenta regresiva y combate dinámico |
| 5 | **Round Results** | Resultado individual y comparación |
| 6 | **Behind the Battle** | Análisis estadístico completo |

### Los cuatro modos

| Modo | Qué hace | Gasta crédito |
|---|---|---|
| **LIVE** | Un combate con llamadas reales a OpenAI | sí |
| **REPLAY** | Reproduce un combate guardado | **no** |
| **BENCHMARK** | El experimento estadístico completo | sí |
| **PILOT** | Prueba pequeña antes del benchmark | sí |

### Todo indicador viene de un evento real

Las barras de energía (8,000 tokens), el contador de golpes (15 llamadas),
el cronómetro (120 s), las herramientas usadas, los estados de
planificación / ejecución / verificación y el registro en vivo se alimentan
del flujo de `events.py`. **No se inventa ninguna acción, tiempo, consumo
ni resultado** para que la pantalla se vea mejor.

Eso tiene dos consecuencias de diseño:

- La TUI es un **consumidor** del flujo, no una reimplementación del motor.
- **REPLAY no es código aparte**: es releer el JSONL guardado y re-emitirlo
  respetando los tiempos originales. El mismo reductor `CombatState` sirve
  para LIVE y para REPLAY, así que no puede haber dos versiones de lo que
  ocurrió — hay un test que lo verifica.

Las llamadas a la API corren en **workers en segundo plano de Textual**:
la interfaz sigue fluida mientras se espera al modelo.

El bus de eventos **rechaza** payloads con cadenas privadas de razonamiento
(`reasoning`, `thinking`, `chain_of_thought`, …). No las filtra en
silencio: lanza. Así el incumplimiento se descubre al escribir el agente y
no en el escenario de PyDay. Lo que sí se muestra: acciones observables,
planes explícitos, llamadas a herramientas y estados.

La clave de API **nunca** se muestra en la interfaz. La TUI solo consulta
`config.api_key_present()`, que devuelve un booleano, para habilitar o
deshabilitar los modos que gastan crédito.

### Compatibilidad de terminal

El arte ASCII y los caracteres Unicode se eligieron para renderizar en la
consola de Windows y en la terminal integrada de VS Code sin depender de
una fuente con emoji a color.

---

## Análisis estadístico

Las 1,200 ejecuciones **no** son independientes: hay 10 repeticiones por
tarea y 30 tareas. El análisis lo trata como tal — bootstrap agrupado por
tarea, comparaciones pareadas, corrección de Holm, tamaños del efecto,
cortes por categoría y dificultad, estabilidad entre repeticiones y
frontera de Pareto sobre (exactitud, costo) y (exactitud, latencia).

### Regla de decisión, pre-registrada

Una arquitectura A se declara mejor que B **solo si**:

- la comparación pareada es significativa tras corrección de Holm (α = 0.05), **y**
- la diferencia de riesgo es **≥ 5 puntos porcentuales**.

Si se cumple solo una de las dos, se reporta **no concluyente**.

No se declara ganador universal. El veredicto se reporta por dimensión.

---

## Presupuesto

- Modelo: `gpt-6-luna` vía Responses API con function calling.
- Precios consultados el **2026-12-10**: entrada $0.10/M, entrada cacheada
  $0.01/M, salida $0.50/M.
- Crédito total USD 5. **Tope duro del experimento: USD 4.**

1,200 ejecuciones **no** son 1,200 llamadas: cada ejecución hace entre 1 y
15. Son ~4,800 llamadas. Costo realista estimado: **USD 1.50 a 3.00**.

Dos controles independientes:

- `budget.py` — presupuesto por ejecución (llamadas, tokens, tiempo).
- `spend_ledger.py` — gasto acumulado en USD, persistente en disco, que
  detiene el experimento antes de cruzar el tope.

Antes del benchmark se verifica con `client.models.list()` que `gpt-6-luna`
exista en la cuenta. Si no está, se falla con un mensaje explícito.
**Nunca se sustituye el modelo en silencio.**

Los tokens de razonamiento ya están dentro de los de salida: no se cuentan
dos veces.

---

## Reglas de honestidad

- No se inventan resultados. El modo simulado se marca como **SIMULACIÓN** y
  sus datos se mantienen separados de los reales.
- No se ocultan ejecuciones fallidas. Se registra el motivo de finalización:
  `success`, `incorrect_answer`, `max_calls`, `token_budget_exceeded`,
  `timeout`, `tool_error`, `api_error`, `invalid_response`,
  `spend_cap_reached`.
- No se afirma que las integraciones reales fueron probadas si no se hicieron
  llamadas reales.
- No se muestran cadenas privadas de razonamiento del modelo: solo acciones
  observables, planes explícitos, llamadas a herramientas y estados.

---

## Dónde vive cada cosa

Todo el proyecto se desarrolla y se ejecuta **dentro de VS Code, con
Python**. Sin web, sin Cloudflare, sin React, sin Streamlit, sin Pygame.

| Superficie | Función |
|---|---|
| VS Code (`F:\REPO\py-day`) | Todo el código real |
| GitHub | Repositorio, enlace de la última diapositiva |
| `python arena.py` | La Arena: TUI de combate, y punto de entrada único |
| Terminal / laptop | Ejecutar el benchmark con llamadas reales |

Hay **un solo motor**. La TUI lo importa y consume su flujo de eventos; no
reimplementa ninguna arquitectura.

---

## Paleta visual

| Color | Hex |
|---|---|
| Crema | `#F4EFE5` |
| Coral | `#F17B50` |
| Carbón | `#33312D` |
| Azul | `#7796AE` |
| Oliva | `#92996D` |
| Rosado | `#EDB5B8` |

---

## Licencia

Pendiente de definir antes de publicar.
# arena-de-agentes
