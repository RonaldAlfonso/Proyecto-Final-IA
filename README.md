# Segmentación óptima de contenido

Sistema que divide una secuencia de fragmentos de texto en segmentos contiguos que maximizan la coherencia interna. Combina **Programación Dinámica** como algoritmo de optimización con un **LLM local** (via Ollama) como función de coste semántico.

---

## Requisitos

- Python 3.10 o superior
- [Ollama](https://ollama.com) instalado y corriendo
- Modelo de lenguaje descargado en Ollama (por defecto: `phi3`)

---

## Instalación

### 1. Instalar Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Descargar el modelo de lenguaje

```bash
ollama pull phi3
```

Modelos alternativos (más lentos pero más precisos):

```bash
ollama pull llama3.2
ollama pull mistral
```

### 3. Instalar dependencias Python

```bash
pip3 install -r requirements.txt
```

---

## Configuración del LLM

El modelo y la URL de Ollama se configuran en las primeras líneas de [segmentator.py](segmentator.py):

```python
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO     = "phi3:latest"
```

Para cambiar de modelo basta con modificar `MODELO`:

```python
MODELO = "llama3.2:latest"
```

El sistema funciona con cualquier modelo disponible en Ollama. Modelos más grandes producen scores de cohesión más precisos a costa de mayor tiempo de inferencia.

---

## Ejecución

### Arrancar Ollama (si no está corriendo)

```bash
ollama serve
```

### Demo rápida (2 ejemplos)

```bash
python3 demo.py
```

### Ver el dataset completo

```bash
python3 dataset.py
```

### Experimentos completos (todas las instancias, todos los λ)

```bash
python3 experiments.py
```

### Experimento sobre una instancia concreta

```bash
python3 experiments.py --id noticias_clima_economia
python3 experiments.py --id articulo_deep_learning
python3 experiments.py --id cocina_vs_deporte
python3 experiments.py --id programacion_conceptos
python3 experiments.py --id historia_eventos
python3 experiments.py --id biologia_procesos
python3 experiments.py --id filosofia_ramas
python3 experiments.py --id ciudades_del_mundo
```

### Filtrar por dominio

```bash
python3 experiments.py --dominio historia
python3 experiments.py --dominio ciencia
```

### Ver cada llamada al LLM en tiempo real

```bash
python3 experiments.py --verbose
```

---

## Uso como librería

```python
from segmentator import segmentar

fragmentos = [
    "Las redes neuronales surgieron en los años 90.",
    "LeCun demostró su eficacia en reconocimiento de dígitos.",
    "La inflación bajó al 2.3% en el último trimestre.",
    "El BCE mantuvo los tipos de interés sin cambios.",
]

segmentos = segmentar(fragmentos, lamda=1.0)
# → [[frag0, frag1], [frag2, frag3]]
```

Parámetros de `segmentar()`:

| Parámetro | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `fragmentos` | `list[str]` | — | Textos a segmentar |
| `lamda` | `float` | `1.0` | Penalización por segmento. Mayor → menos segmentos |
| `modelo` | `str` | `"phi3:latest"` | Modelo de Ollama |
| `max_longitud_segmento` | `int` | `None` | Límite de fragmentos por segmento |
| `verbose` | `bool` | `True` | Imprimir progreso |

---

## Estructura del proyecto

```
.
├── segmentator.py   # algoritmo principal: LLM + DP
├── dataset.py       # instancias de prueba y métricas (Pk score)
├── experiments.py   # comparación de configuraciones
├── demo.py          # ejemplos de uso rápido
└── requirements.txt # dependencias Python
```

---

## Cómo funciona

### 1. Evaluación de cohesión con el LLM

Para cada posible segmento `[i..j]`, el LLM recibe los fragmentos y responde con un score entre 0.0 y 1.0:

```
0.0 → temas completamente distintos
1.0 → un único tema, perfectamente cohesionado
```

Todos los scores se almacenan en la matriz `C[(i,j)]`. Con `max_longitud_segmento=L`, el número de llamadas al LLM es `O(n·L)` en vez de `O(n²)`.

### 2. Programación Dinámica

La DP encuentra la partición que maximiza la puntuación total:

```
dp[k] = max sobre j < k de:
            dp[j]  +  (k-j) × C[(j, k-1)]  -  λ
```

- `dp[j]` — mejor solución ya conocida para los primeros `j` fragmentos
- `(k-j) × C[(j, k-1)]` — ganancia de agrupar los fragmentos `[j..k-1]` en un segmento (cohesión ponderada por longitud)
- `λ` — penalización por crear ese segmento

La matriz de cohesión se construye una sola vez. La DP puede ejecutarse con distintos valores de `λ` sin coste adicional de LLM.

### 3. Backtracking

La tabla `split[k]` registra dónde empieza el último segmento de la solución óptima para `k` fragmentos. Siguiendo `split` hacia atrás desde `k=n` se reconstruyen todos los cortes.

---

## Tiempos de ejecución aproximados (phi3, CPU)

| Fragmentos | Llamadas LLM | Tiempo matriz | Tiempo DP |
|---|---|---|---|
| 6 | 20 | ~4 min | < 1 ms |
| 8 | 30 | ~6 min | < 1 ms |
| 9 | 35 | ~7 min | < 1 ms |

El cuello de botella es siempre la construcción de la matriz de cohesión. La DP es instantánea.
