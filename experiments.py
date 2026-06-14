"""
experiments.py — Comparación de configuraciones para segmentación óptima.

Para cada instancia del dataset:
  1. Construye la matriz de cohesión UNA SOLA VEZ (comparte el coste LLM).
  2. Guarda la matriz en matrices/<id>.json para uso posterior (Sim 2, 3).
  3. Ejecuta la DP con distintos valores de λ.
  4. Ejecuta el Greedy con distintos umbrales θ.
  5. Imprime tablas comparativas y resumen global DP vs Greedy.
  6. Al finalizar todos los experimentos, corre Sim 2 sobre las C reales.

Uso:
    python3 experiments.py                      # todas las instancias
    python3 experiments.py --id noticias_clima_economia
    python3 experiments.py --dominio historia
    python3 experiments.py --verbose            # muestra cada llamada al LLM
    python3 experiments.py --skip-sim2          # omite el barrido λ al final
"""

import argparse
import json
import time
from pathlib import Path

from segmentator import construir_matriz_cohesion, dp_segmentar, MODELO
from greedy import greedy_segmentar
from dataset import (
    cargar_todas,
    cargar_por_id,
    cargar_por_dominio,
    pk_score,
)

# ─── Configuración del experimento ────────────────────────────────────────────

LAMBDAS          = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
UMBRALES_GREEDY  = [0.3, 0.5, 0.7, 0.9]
MAX_LONGITUD_SEGMENTO = 5
MATRICES_DIR     = Path("matrices")


# ─── Fila de resultados ───────────────────────────────────────────────────────

def evaluar(
    segmentacion: list[list[str]],
    fragmentos: list[str],
    gt: list[list[int]],
    score: float,
    etiqueta: str,
) -> dict:
    return {
        "config":    etiqueta,
        "n_segs":    len(segmentacion),
        "n_segs_gt": len(gt),
        "pk":        pk_score(segmentacion, fragmentos, gt),
        "score":     score,
    }


# ─── Formato de tabla ─────────────────────────────────────────────────────────

CW = {"config": 16, "n_segs": 6, "pk": 8, "score": 10}

CABECERA = (
    f"{'Configuración':<{CW['config']}} "
    f"{'#Segs':>{CW['n_segs']}} "
    f"{'#GT':>4} "
    f"{'Pk ↓':>{CW['pk']}} "
    f"{'Score':>{CW['score']}}"
)
SEP = "─" * len(CABECERA)


def fila(r: dict) -> str:
    sc = f"{r['score']:.4f}" if r["score"] is not None else "   N/A  "
    return (
        f"{r['config']:<{CW['config']}} "
        f"{r['n_segs']:>{CW['n_segs']}} "
        f"{r['n_segs_gt']:>4} "
        f"{r['pk']:>{CW['pk']}.4f} "
        f"{sc:>{CW['score']}}"
    )


# ─── Guardar/cargar C ─────────────────────────────────────────────────────────

def _guardar_C(C: dict, ruta: Path) -> None:
    datos = {f"{k[0]},{k[1]}": v for k, v in C.items()}
    ruta.write_text(json.dumps(datos))


# ─── Experimento por instancia ────────────────────────────────────────────────

def ejecutar_instancia(inst: dict, verbose_llm: bool = False) -> tuple[list[dict], dict]:
    """
    Retorna (resultados, C):
      - resultados: lista de dicts con métricas por configuración
      - C: la matriz de cohesión construida con el LLM (guardada en disco)
    """
    fragmentos = inst["fragmentos"]
    gt         = inst["segmentacion_esperada"]

    print(f"\n{'═'*60}")
    print(f"  {inst['id']}  |  {inst['dominio']}  |  {len(fragmentos)} frags  |  GT={len(gt)} segs")
    print(f"{'═'*60}")

    # Construir la matriz de cohesión una sola vez
    print("\n[LLM] Construyendo matriz de cohesión...\n")
    t0 = time.perf_counter()
    C = construir_matriz_cohesion(
        fragmentos,
        modelo=MODELO,
        max_longitud_segmento=MAX_LONGITUD_SEGMENTO,
        verbose=verbose_llm,
    )
    t_llm = time.perf_counter() - t0
    print(f"  → Matriz lista en {t_llm:.1f}s  ({len(C)} llamadas al LLM)")

    # Guardar C en disco para uso en simulaciones
    MATRICES_DIR.mkdir(exist_ok=True)
    ruta_C = MATRICES_DIR / f"{inst['id']}.json"
    _guardar_C(C, ruta_C)
    print(f"  → Matriz guardada en {ruta_C}")

    resultados = []
    print(f"\n{CABECERA}")

    # ── DP ────────────────────────────────────────────────────────────────────
    print(f"{'─'*CW['config']}  [DP]")
    for lam in LAMBDAS:
        segs, dp_tabla, _ = dp_segmentar(fragmentos, C, lam)
        r = evaluar(segs, fragmentos, gt,
                    score=dp_tabla[len(fragmentos)],
                    etiqueta=f"DP  λ={lam:.2f}")
        resultados.append(r)
        print(fila(r))

    # ── Greedy ────────────────────────────────────────────────────────────────
    print(f"{'─'*CW['config']}  [Greedy]")
    for umbral in UMBRALES_GREEDY:
        segs = greedy_segmentar(fragmentos, C, umbral)
        r = evaluar(segs, fragmentos, gt,
                    score=None,
                    etiqueta=f"Greedy θ={umbral:.1f}")
        resultados.append(r)
        print(fila(r))

    print(SEP)

    # Mejor de cada familia
    dp_res     = [r for r in resultados if r["config"].startswith("DP")]
    greedy_res = [r for r in resultados if r["config"].startswith("Greedy")]
    mejor_dp     = min(dp_res,     key=lambda r: r["pk"])
    mejor_greedy = min(greedy_res, key=lambda r: r["pk"])
    print(f"  Mejor DP    : {mejor_dp['config']}  (Pk={mejor_dp['pk']:.4f})")
    print(f"  Mejor Greedy: {mejor_greedy['config']}  (Pk={mejor_greedy['pk']:.4f})")

    return resultados, C


# ─── Resumen global ───────────────────────────────────────────────────────────

def imprimir_resumen(todos: list[tuple[str, list[dict]]]) -> None:
    print(f"\n\n{'═'*60}")
    print(f"  RESUMEN GLOBAL  ({len(todos)} instancias)")
    print(f"{'═'*60}\n")

    configs = (
        [f"DP  λ={l:.2f}" for l in LAMBDAS] +
        [f"Greedy θ={u:.1f}" for u in UMBRALES_GREEDY]
    )
    acum = {c: [] for c in configs}

    for _, resultados in todos:
        for r in resultados:
            if r["config"] in acum:
                acum[r["config"]].append(r["pk"])

    print(f"{'Configuración':<18}  {'Pk medio':>10}  {'Pk mín':>8}  {'Pk máx':>8}")
    print("─" * 50)

    print("  [DP]")
    for cfg in [c for c in configs if c.startswith("DP")]:
        vals = acum[cfg]
        if vals:
            print(f"  {cfg:<16}  {sum(vals)/len(vals):>10.4f}  {min(vals):>8.4f}  {max(vals):>8.4f}")

    print("  [Greedy]")
    for cfg in [c for c in configs if c.startswith("Greedy")]:
        vals = acum[cfg]
        if vals:
            print(f"  {cfg:<16}  {sum(vals)/len(vals):>10.4f}  {min(vals):>8.4f}  {max(vals):>8.4f}")

    # Ganador global
    candidatos = [c for c in configs if acum[c]]
    mejor_global     = min(candidatos, key=lambda c: sum(acum[c]) / len(acum[c]))
    mejor_media      = sum(acum[mejor_global]) / len(acum[mejor_global])
    mejor_dp_cfg     = min([c for c in configs if c.startswith("DP") and acum[c]],
                           key=lambda c: sum(acum[c]) / len(acum[c]))
    mejor_greedy_cfg = min([c for c in configs if c.startswith("Greedy") and acum[c]],
                           key=lambda c: sum(acum[c]) / len(acum[c]))
    media_dp     = sum(acum[mejor_dp_cfg]) / len(acum[mejor_dp_cfg])
    media_greedy = sum(acum[mejor_greedy_cfg]) / len(acum[mejor_greedy_cfg])

    print(f"\n  Ganador global : {mejor_global}  (Pk={mejor_media:.4f})")
    print(f"  Mejor DP       : {mejor_dp_cfg}  (Pk={media_dp:.4f})")
    print(f"  Mejor Greedy   : {mejor_greedy_cfg}  (Pk={media_greedy:.4f})")
    if media_dp < media_greedy:
        diff = (media_greedy - media_dp) / media_greedy * 100
        print(f"  DP supera a Greedy en {diff:.1f}%")
    else:
        diff = (media_dp - media_greedy) / media_dp * 100
        print(f"  Greedy supera a DP en {diff:.1f}%")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Experimentos: DP vs Greedy"
    )
    parser.add_argument("--id",      help="ID de una instancia concreta")
    parser.add_argument("--dominio", help="Filtrar por dominio")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar cada llamada al LLM")
    parser.add_argument("--skip-sim2", action="store_true", dest="skip_sim2",
                        help="Omitir Simulación 2 al final")
    args = parser.parse_args()

    if args.id:
        instancias = [cargar_por_id(args.id)]
    elif args.dominio:
        instancias = cargar_por_dominio(args.dominio)
    else:
        instancias = cargar_todas()

    print(f"\n{'█'*60}")
    print(f"  Experimentos: DP vs Greedy")
    print(f"  Modelo : {MODELO}")
    print(f"  λ DP   : {LAMBDAS}")
    print(f"  θ Greedy: {UMBRALES_GREEDY}")
    print(f"  Instancias: {len(instancias)}  |  max_seg: {MAX_LONGITUD_SEGMENTO}")
    print(f"{'█'*60}")

    todos = []
    instancias_y_C = []
    for inst in instancias:
        resultados, C = ejecutar_instancia(inst, verbose_llm=args.verbose)
        todos.append((inst["id"], resultados))
        instancias_y_C.append((inst, C))

    if len(todos) > 1:
        imprimir_resumen(todos)

    # ── Simulación 2 sobre todas las C reales ─────────────────────────────────
    if not args.skip_sim2 and len(instancias_y_C) > 0:
        from simulations import sim_lambda_sweep_resumen
        if len(instancias_y_C) == 1:
            # Instancia única: salida completa con gráficos ASCII
            from simulations import sim_lambda_sweep
            sim_lambda_sweep(instancias_y_C[0][0], instancias_y_C[0][1], verbose=True)
        else:
            # Múltiples instancias: tabla compacta resumen
            sim_lambda_sweep_resumen(instancias_y_C)

    print("\nExperimentos completados.\n")


if __name__ == "__main__":
    main()
