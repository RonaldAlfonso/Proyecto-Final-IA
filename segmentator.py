"""
Segmentación óptima de contenido
---------------------------------
Algoritmo: Programación Dinámica
Función de coste: LLM via Mistral API

Recurrencia:
    dp[k] = max sobre j<k de ( dp[j] + (k-j)*C[j..k-1] - lambda )

Requiere: MISTRAL_API_KEY y MISTRAL_MODEL en el archivo env
"""

import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from mistralai.client.sdk import Mistral

load_dotenv(Path(__file__).parent / "env")

# ─── Configuración de Mistral ─────────────────────────────────────────────────

MODELO = os.environ["MISTRAL_MODEL"]
_client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])


# ─── 1. FUNCIÓN DE COSTE: el LLM evalúa la cohesión ──────────────────────────

def evaluar_cohesion(fragmentos: list[str], modelo: str = MODELO) -> float:
    """
    Llama a Mistral con un segmento de fragmentos y devuelve un score
    de cohesión semántica entre 0.0 y 1.0.

    Esta es la función de coste de la DP.
    """
    texto = "\n".join(f"- {f}" for f in fragmentos)

    prompt = f"""Evalúa la cohesión semántica de los siguientes fragmentos de texto.
¿Forman un bloque temáticamente unido y coherente?

{texto}

Responde ÚNICAMENTE con un número decimal entre 0.0 y 1.0:
- 0.0 = temas completamente distintos, sin coherencia
- 1.0 = un único tema, perfectamente cohesionado

Solo el número. Nada más."""

    time.sleep(1.5)  # pausa base entre llamadas para no saturar el rate limit

    for intento in range(8):
        try:
            respuesta = _client.chat.complete(
                model=modelo,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            break
        except Exception as e:
            if "429" in str(e) and intento < 7:
                espera = 5 * (2 ** intento)   # 5, 10, 20, 40, 80, 160, 320s
                print(f"  [rate limit] esperando {espera}s...")
                time.sleep(espera)
            else:
                raise

    texto_respuesta = respuesta.choices[0].message.content.strip()

    match = re.search(r"\d+\.?\d*", texto_respuesta)
    if not match:
        raise ValueError(f"El LLM no devolvió un número: '{texto_respuesta}'")

    score = float(match.group())
    return max(0.0, min(1.0, score))


# ─── 2. PRECÓMPUTO: construir la matriz de cohesión C[i][j] ──────────────────

def construir_matriz_cohesion(
    fragmentos: list[str],
    modelo: str = MODELO,
    max_longitud_segmento: int = None,
    verbose: bool = True
) -> dict[tuple, float]:
    """
    Precalcula C[(i, j)] para todos los segmentos válidos [i..j].

    max_longitud_segmento limita el tamaño máximo de un segmento,
    reduciendo el número de llamadas al LLM de O(n²) a O(n·L).
    """
    n = len(fragmentos)
    if max_longitud_segmento is None:
        max_longitud_segmento = n

    C = {}
    llamadas = 0

    for i in range(n):
        for j in range(i, min(i + max_longitud_segmento, n)):
            segmento = fragmentos[i:j + 1]
            score = evaluar_cohesion(segmento, modelo)
            C[(i, j)] = score
            llamadas += 1
            if verbose:
                etiqueta = " | ".join(
                    s[:35] + "..." if len(s) > 35 else s
                    for s in segmento
                )
                print(f"  C[{i},{j}] = {score:.2f}  →  [{etiqueta}]")

    if verbose:
        print(f"\n  Total llamadas al LLM: {llamadas}")

    return C


# ─── 3. DP: encontrar la partición óptima ────────────────────────────────────

def dp_segmentar(
    fragmentos: list[str],
    C: dict[tuple, float],
    lamda: float = 1.0
) -> tuple[list[list[str]], list[float], list[int]]:
    """
    Programación dinámica para segmentación óptima.

    Recurrencia:
        dp[k] = max_{j < k} ( dp[j] + (k-j) * C[(j, k-1)] - lamda )

    El factor (k-j) pondera la cohesión por la longitud del segmento,
    evitando que segmentos de un solo elemento dominen la solución
    (un único fragmento siempre tiene C=1.0 pero aporta poco contexto).

    Parámetros:
        fragmentos: lista de textos a segmentar
        C: matriz de cohesión precalculada
        lamda: penalización por crear un nuevo segmento (escala con la longitud)

    Retorna:
        segmentos: lista de segmentos encontrados
        dp: tabla de puntuaciones óptimas
        split: tabla de cortes óptimos (para backtracking)
    """
    n = len(fragmentos)

    dp = [float('-inf')] * (n + 1)
    dp[0] = 0.0
    split = [-1] * (n + 1)

    for k in range(1, n + 1):
        for j in range(k):
            if (j, k - 1) not in C:
                continue
            candidato = dp[j] + (k - j) * C[(j, k - 1)] - lamda
            if candidato > dp[k]:
                dp[k] = candidato
                split[k] = j

    # Backtracking
    segmentos = []
    k = n
    while k > 0:
        j = split[k]
        segmentos.insert(0, fragmentos[j:k])
        k = j

    return segmentos, dp, split


# ─── 4. PIPELINE COMPLETO ─────────────────────────────────────────────────────

def segmentar(
    fragmentos: list[str],
    lamda: float = 1.0,
    modelo: str = MODELO,
    max_longitud_segmento: int = None,
    verbose: bool = True
) -> list[list[str]]:
    """
    Pipeline completo:
      1. Construye la matriz de cohesión usando el LLM local
      2. Ejecuta la DP para encontrar la partición óptima
      3. Devuelve los segmentos

    Parámetros:
        fragmentos: textos a segmentar
        lamda: penalización por corte (bajo=muchos segmentos, alto=pocos)
        modelo: modelo de Ollama a usar
        max_longitud_segmento: límite de tamaño de segmento
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  Modelo: {modelo}  |  λ = {lamda}  |  {len(fragmentos)} fragmentos")
        print(f"{'='*60}")
        print("\n[1] Construyendo matriz de cohesión...\n")

    C = construir_matriz_cohesion(fragmentos, modelo, max_longitud_segmento, verbose)

    if verbose:
        print("\n[2] Ejecutando DP...\n")

    segmentos, dp, split = dp_segmentar(fragmentos, C, lamda)

    if verbose:
        print(f"\n[3] Solución óptima  —  score total: {dp[len(fragmentos)]:.3f}")
        print(f"    Segmentos encontrados: {len(segmentos)}\n")
        for i, seg in enumerate(segmentos, 1):
            idx_inicio = fragmentos.index(seg[0])
            coh = C[(idx_inicio, idx_inicio + len(seg) - 1)]
            print(f"  Segmento {i}  (cohesión={coh:.2f}):")
            for f in seg:
                print(f"    · {f}")
        print()

    return segmentos