"""
greedy.py — Segmentación voraz por umbral de cohesión.

Algoritmo alternativo a la DP: en vez de evaluar todas las particiones
posibles, toma decisiones locales fragmento a fragmento.

Reutiliza la misma matriz C que construye segmentator.py, por lo que
la comparación DP vs Greedy es justa (mismas llamadas al LLM).
"""

from segmentator import construir_matriz_cohesion, MODELO


# ─── Algoritmo greedy ─────────────────────────────────────────────────────────

def greedy_segmentar(
    fragmentos: list[str],
    C: dict[tuple, float],
    umbral: float = 0.5,
) -> list[list[str]]:
    """
    Segmentación voraz: expande el segmento actual mientras la cohesión
    acumulada C[(inicio, k)] supere el umbral. Corta en cuanto baja.

    A diferencia de la DP, toma decisiones locales sin revisar el futuro
    ni reconsiderar cortes anteriores.

    Complejidad: O(n) sobre la matriz C ya construida.

    Parámetros:
        fragmentos : lista de textos a segmentar
        C          : matriz de cohesión precalculada (de segmentator.py)
        umbral     : mínima cohesión aceptable para extender el segmento
                     alto (0.9) → muchos segmentos pequeños
                     bajo (0.3) → pocos segmentos grandes
    """
    n = len(fragmentos)
    segmentos = []
    inicio = 0

    for k in range(1, n):
        clave = (inicio, k)
        # Si el segmento no fue evaluado (excede max_longitud) o cae bajo el umbral → corte
        if clave not in C or C[clave] < umbral:
            segmentos.append(fragmentos[inicio:k])
            inicio = k

    segmentos.append(fragmentos[inicio:n])
    return segmentos


# ─── Pipeline completo (para uso directo) ─────────────────────────────────────

def segmentar_greedy(
    fragmentos: list[str],
    umbral: float = 0.5,
    modelo: str = MODELO,
    max_longitud_segmento: int = None,
    verbose: bool = True,
) -> list[list[str]]:
    """
    Pipeline completo greedy:
      1. Construye la matriz de cohesión con el LLM
      2. Aplica el algoritmo greedy con el umbral dado
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  [Greedy] Modelo: {modelo}  |  umbral={umbral}  |  {len(fragmentos)} fragmentos")
        print(f"{'='*60}\n")

    C = construir_matriz_cohesion(fragmentos, modelo, max_longitud_segmento, verbose)
    segmentos = greedy_segmentar(fragmentos, C, umbral)

    if verbose:
        print(f"\n  Segmentos encontrados: {len(segmentos)}")
        for i, seg in enumerate(segmentos, 1):
            print(f"  Segmento {i}:")
            for f in seg:
                print(f"    · {f}")

    return segmentos
