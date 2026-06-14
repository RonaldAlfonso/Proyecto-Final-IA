"""
simulations.py — Tres simulaciones sobre el sistema de segmentación.

Simulación 1: Barrido continuo de λ
    Ejecuta la DP con 150 valores de λ sin coste LLM adicional y muestra cómo
    evoluciona el número de segmentos y el Pk score. Detecta plateaus y el rango
    óptimo de λ para cada instancia.

    También expone sim_lambda_sweep_resumen() para correr Sim 2 en batch sobre
    varias instancias con sus C reales (llamada desde experiments.py).

Simulación 2: Robustez al ruido
    Añade ruido gaussiano a una matriz C ya construida y compara la degradación
    del Pk de DP vs Greedy bajo distintas intensidades de ruido (σ = 0..0.30).
    Cuantifica qué algoritmo es más robusto a errores del LLM.

Simulación 3: Complejidad empírica
    Reemplaza el LLM por un mock que SOLO cuenta llamadas (retorna 0.7 fijo).
    Verifica empíricamente que el número de llamadas es O(n²) sin límite y
    O(n·L) con límite de longitud de segmento.  También mide t_matriz vs t_DP
    para mostrar que la DP es despreciable frente a construir C.

Uso:
    python3 simulations.py --sim 2 --sintetico
    python3 simulations.py --sim 3 --sintetico
    python3 simulations.py --sim 4
    python3 simulations.py --all --sintetico

    Con LLM real (lento, consume API):
    python3 simulations.py --sim 2 --id cocina_vs_deporte --cache mi_C.json
    python3 simulations.py --sim 3 --id cocina_vs_deporte --cache mi_C.json
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import segmentator as _seg_module
from segmentator import dp_segmentar, construir_matriz_cohesion, MODELO
from greedy import greedy_segmentar
from dataset import cargar_por_id, pk_score


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades compartidas
# ══════════════════════════════════════════════════════════════════════════════

def _generar_C_sintetica(fragmentos, segmentacion_esperada,
                         cohesion_interna=0.85, cohesion_externa=0.15,
                         max_longitud=None):
    """
    Genera una matriz de cohesión sintética block-diagonal a partir del GT.
    Valores altos dentro de cada segmento, bajos entre segmentos distintos.
    Añade varianza pequeña (σ=0.03) para que sea más realista que un bloque perfecto.
    """
    n = len(fragmentos)
    if max_longitud is None:
        max_longitud = n

    pertenencia = {}
    for seg_id, grupo in enumerate(segmentacion_esperada):
        for idx in grupo:
            pertenencia[idx] = seg_id

    C = {}
    for i in range(n):
        for j in range(i, min(i + max_longitud, n)):
            mismos = all(pertenencia.get(k) == pertenencia.get(i) for k in range(i, j + 1))
            base = cohesion_interna if mismos else cohesion_externa
            C[(i, j)] = max(0.0, min(1.0, base + random.gauss(0, 0.03)))
    return C


def _guardar_C(C, ruta):
    datos = {f"{k[0]},{k[1]}": v for k, v in C.items()}
    Path(ruta).write_text(json.dumps(datos, indent=2))
    print(f"  [cache] Matriz guardada en {ruta}")


def _cargar_C(ruta):
    datos = json.loads(Path(ruta).read_text())
    return {tuple(int(x) for x in k.split(",")): v for k, v in datos.items()}


def _obtener_C(inst, args):
    """Obtiene la matriz C según los flags del usuario (cache > sintetico > LLM)."""
    if args.cache and Path(args.cache).exists():
        print(f"  [cache] Cargando C desde {args.cache}")
        return _cargar_C(args.cache)

    if args.sintetico:
        print("  [sintetico] Generando C block-diagonal desde ground truth...")
        return _generar_C_sintetica(
            inst["fragmentos"],
            inst["segmentacion_esperada"],
            max_longitud=args.max_longitud,
        )

    print("  [LLM] Construyendo C (puede tardar varios minutos)...")
    C = construir_matriz_cohesion(
        inst["fragmentos"],
        modelo=MODELO,
        max_longitud_segmento=args.max_longitud,
        verbose=args.verbose,
    )
    if args.cache:
        _guardar_C(C, args.cache)
    return C


# ══════════════════════════════════════════════════════════════════════════════
# Simulación 1 — Barrido continuo de λ
# ══════════════════════════════════════════════════════════════════════════════

def sim_lambda_sweep(inst, C, n_puntos=150, lambda_max=5.0, verbose=True):
    """
    Ejecuta dp_segmentar con n_puntos valores de λ entre 0 y lambda_max.
    La DP es instantánea, así que 150 ejecuciones cuestan < 1 ms.

    verbose=True  → imprime tabla de plateaus y gráficos ASCII completos.
    verbose=False → silencioso, solo retorna datos (útil para batch).

    Retorna dict con claves:
      'resultados': lista de {lambda, n_segs, pk}
      'plateaus':   lista de (lam_inicio, lam_fin, n_segs, pk_min)
      'mejor':      el punto {lambda, n_segs, pk} con menor pk
    """
    fragmentos = inst["fragmentos"]
    gt = inst["segmentacion_esperada"]
    gt_n = inst["num_segmentos_esperados"]

    lambdas = [lambda_max * (i + 1) / n_puntos for i in range(n_puntos)]

    resultados = []
    for lam in lambdas:
        segs, dp_tabla, _ = dp_segmentar(fragmentos, C, lam)
        pk = pk_score(segs, fragmentos, gt)
        resultados.append({"lambda": lam, "n_segs": len(segs), "pk": pk})

    # ── Detectar plateaus (zonas donde n_segs es constante) ──────────────────
    plateaus = []
    prev_n = None
    lam_inicio = lambdas[0]
    pk_min_plateau = float("inf")

    for r in resultados:
        if r["n_segs"] != prev_n:
            if prev_n is not None:
                plateaus.append((lam_inicio, r["lambda"], prev_n, pk_min_plateau))
            lam_inicio = r["lambda"]
            prev_n = r["n_segs"]
            pk_min_plateau = r["pk"]
        else:
            pk_min_plateau = min(pk_min_plateau, r["pk"])
    if prev_n is not None:
        plateaus.append((lam_inicio, lambdas[-1], prev_n, pk_min_plateau))

    mejor = min(resultados, key=lambda r: r["pk"])

    if verbose:
        print(f"\n{'═'*62}")
        print(f"  SIMULACIÓN 2 — Barrido continuo de λ")
        print(f"  Instancia : {inst['id']}  |  GT = {gt_n} segmentos  |  {n_puntos} puntos λ")
        print(f"{'═'*62}")

        print(f"\n  Plateaus detectados (zonas estables):\n")
        print(f"  {'λ inicio':>10}  {'λ fin':>10}  {'#Segs':>6}  {'Pk mín':>8}  {'':>5}")
        print(f"  {'─' * 46}")
        for lam_i, lam_f, n_s, pk_m in plateaus:
            marca = " ◄ GT" if n_s == gt_n else "     "
            print(f"  {lam_i:>10.3f}  {lam_f:>10.3f}  {n_s:>6}  {pk_m:>8.4f}{marca}")

        print(f"\n  Mejor Pk = {mejor['pk']:.4f}  en  λ = {mejor['lambda']:.3f}  "
              f"({mejor['n_segs']} segmentos)")

        # ── Gráfico ASCII: #segmentos vs λ ────────────────────────────────────
        max_segs = max(r["n_segs"] for r in resultados)
        anchura = 64
        paso = max(1, len(resultados) // anchura)
        puntos = resultados[::paso]
        n_cols = len(puntos)

        print(f"\n  Curva #segmentos vs λ  (GT={gt_n} marcado con ▓, resto con ·)\n")
        for fila_n in range(max_segs, 0, -1):
            linea = f"  {fila_n:>3} │"
            for p in puntos:
                if p["n_segs"] == fila_n:
                    linea += "▓" if fila_n == gt_n else "·"
                else:
                    linea += " "
            print(linea)
        print(f"       └{'─' * n_cols}")
        print(f"        λ=0{'':>{n_cols - 10}}λ={lambda_max:.1f}")

        # ── Gráfico ASCII: Pk vs λ ────────────────────────────────────────────
        pk_vals = [p["pk"] for p in puntos]
        pk_min_g = min(pk_vals)
        pk_max_g = max(pk_vals)
        n_filas_pk = 8

        print(f"\n  Pk score vs λ  (menor = mejor)\n")
        for fila_n in range(n_filas_pk, 0, -1):
            umbral_sup = pk_min_g + (pk_max_g - pk_min_g) * fila_n / n_filas_pk
            umbral_inf = pk_min_g + (pk_max_g - pk_min_g) * (fila_n - 1) / n_filas_pk
            etiq = f"{umbral_sup:.2f}"
            linea = f"  {etiq:>6} │"
            for pk in pk_vals:
                linea += "█" if umbral_inf <= pk < umbral_sup else " "
            print(linea)
        print(f"         └{'─' * n_cols}")
        print(f"          λ=0{'':>{n_cols - 11}}λ={lambda_max:.1f}")

    return {"resultados": resultados, "plateaus": plateaus, "mejor": mejor}


def sim_lambda_sweep_resumen(instancias_y_C, n_puntos=150, lambda_max=5.0):
    """
    Corre Sim 2 en silencio sobre una lista de (inst, C) con C real del LLM
    y muestra una tabla compacta con una fila por instancia.

    Llamada automáticamente por experiments.py al final de todos los experimentos.
    """
    print(f"\n{'═'*76}")
    print(f"  SIMULACIÓN 2 — Barrido λ sobre C real del LLM "
          f"({n_puntos} puntos, λ∈[0,{lambda_max}])")
    print(f"{'═'*76}")
    hdr = (f"  {'Instancia':<36} {'n':>2} {'GT':>3} {'Pl':>3}  "
           f"{'λ_ini':>7}  {'λ_fin':>7}  {'Ancho%':>7}  {'Pk_min':>7}  {'λ=0.5':>6}")
    print(hdr)
    print("  " + "─" * 74)

    filas = []
    for inst, C in instancias_y_C:
        r = sim_lambda_sweep(inst, C, n_puntos=n_puntos,
                             lambda_max=lambda_max, verbose=False)
        plateaus = r["plateaus"]
        gt_n = inst["num_segmentos_esperados"]
        n = len(inst["fragmentos"])

        # Plateau correcto = primero con n_segs == gt_n; si no existe, el de menor Pk
        opt = next((p for p in plateaus if p[2] == gt_n), None)
        if opt is None:
            opt = min(plateaus, key=lambda p: p[3])

        lam_i, lam_f, n_s, pk_m = opt
        ancho_pct = (lam_f - lam_i) / lambda_max * 100
        en_p = lam_i <= 0.5 <= lam_f
        marca = "✓" if en_p else "✗"

        print(f"  {inst['id']:<36} {n:>2} {gt_n:>3} {len(plateaus):>3}  "
              f"{lam_i:>7.3f}  {lam_f:>7.3f}  {ancho_pct:>6.1f}%  {pk_m:>7.4f}  {marca:>6}")

        filas.append({
            "id": inst["id"],
            "n": n,
            "gt": gt_n,
            "n_plateaus": len(plateaus),
            "lam_opt_ini": lam_i,
            "lam_opt_fin": lam_f,
            "ancho_pct": ancho_pct,
            "pk_min": pk_m,
            "lambda05_en_plateau": en_p,
        })

    # ── Resumen agregado ──────────────────────────────────────────────────────
    n_ok = sum(1 for f in filas if f["lambda05_en_plateau"])
    ancho_medio = sum(f["ancho_pct"] for f in filas) / len(filas) if filas else 0
    pk_medio = sum(f["pk_min"] for f in filas) / len(filas) if filas else 0

    print(f"\n  λ=0.50 dentro del plateau óptimo  : {n_ok}/{len(filas)} instancias")
    print(f"  Ancho medio del plateau óptimo    : {ancho_medio:.1f}% del rango [0,{lambda_max}]")
    print(f"  Pk mínimo medio (mejor alcanzable): {pk_medio:.4f}")

    return filas


# ══════════════════════════════════════════════════════════════════════════════
# Simulación 2 — Robustez al ruido
# ══════════════════════════════════════════════════════════════════════════════

def sim_noise_robustness(inst, C, sigmas=None, n_trials=100,
                         lamda=0.5, umbral=0.5):
    """
    Para cada nivel de ruido σ, perturba C con ruido gaussiano N(0,σ) y
    ejecuta DP y Greedy n_trials veces. Compara la degradación media del Pk.
    """
    if sigmas is None:
        sigmas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]

    fragmentos = inst["fragmentos"]
    gt = inst["segmentacion_esperada"]

    print(f"\n{'═'*62}")
    print(f"  SIMULACIÓN 3 — Robustez al ruido gaussiano")
    print(f"  Instancia : {inst['id']}")
    print(f"  λ_DP = {lamda}  |  θ_Greedy = {umbral}  |  {n_trials} trials por σ")
    print(f"{'═'*62}\n")

    print(f"  {'σ':>5}  {'DP  media±std':>20}  {'Greedy  media±std':>22}  {'Δ Gr-DP':>9}")
    print(f"  {'─'*62}")

    resultados = []
    for sigma in sigmas:
        pk_dp_list = []
        pk_gr_list = []

        for _ in range(n_trials):
            C_ruidoso = {
                k: max(0.0, min(1.0, v + random.gauss(0, sigma)))
                for k, v in C.items()
            }
            segs_dp, _, _ = dp_segmentar(fragmentos, C_ruidoso, lamda)
            segs_gr = greedy_segmentar(fragmentos, C_ruidoso, umbral)
            pk_dp_list.append(pk_score(segs_dp, fragmentos, gt))
            pk_gr_list.append(pk_score(segs_gr, fragmentos, gt))

        def _stats(lst):
            m = sum(lst) / len(lst)
            s = math.sqrt(sum((x - m) ** 2 for x in lst) / len(lst))
            return m, s

        m_dp, s_dp = _stats(pk_dp_list)
        m_gr, s_gr = _stats(pk_gr_list)
        delta = m_gr - m_dp

        signo = "+" if delta >= 0 else ""
        print(f"  {sigma:>5.2f}  {m_dp:>7.4f} ± {s_dp:<8.4f}  "
              f"{m_gr:>7.4f} ± {s_gr:<8.4f}  {signo}{delta:.4f}")

        resultados.append({
            "sigma": sigma,
            "pk_dp_mean": m_dp, "pk_dp_std": s_dp,
            "pk_greedy_mean": m_gr, "pk_greedy_std": s_gr,
        })

    # ── Resumen ───────────────────────────────────────────────────────────────
    r0 = resultados[0]
    rf = resultados[-1]
    deg_dp = rf["pk_dp_mean"] - r0["pk_dp_mean"]
    deg_gr = rf["pk_greedy_mean"] - r0["pk_greedy_mean"]
    sigma_max = sigmas[-1]

    print(f"\n  Degradación DP     (σ=0 → {sigma_max}): Pk {deg_dp:+.4f}")
    print(f"  Degradación Greedy (σ=0 → {sigma_max}): Pk {deg_gr:+.4f}")

    if abs(deg_dp) < 1e-9 and abs(deg_gr) < 1e-9:
        print("  → Ambos algoritmos son perfectamente robustos en este rango.")
    elif deg_dp <= deg_gr:
        if abs(deg_gr) > 1e-9:
            mejora = (1 - deg_dp / deg_gr) * 100
            print(f"  → DP es más robusto: {mejora:.1f}% menos degradación que Greedy.")
        else:
            print("  → DP es más robusto (Greedy no degrada pero DP tampoco).")
    else:
        if abs(deg_dp) > 1e-9:
            mejora = (1 - deg_gr / deg_dp) * 100
            print(f"  → Greedy es más robusto: {mejora:.1f}% menos degradación que DP.")
        else:
            print("  → Greedy es más robusto.")

    # ── Gráfico ASCII: degradación comparada ─────────────────────────────────
    print(f"\n  Evolución del Pk con σ  (· = DP,  × = Greedy)\n")

    all_pk = [r["pk_dp_mean"] for r in resultados] + \
             [r["pk_greedy_mean"] for r in resultados]
    pk_lo = min(all_pk)
    pk_hi = max(all_pk)
    rango = pk_hi - pk_lo if pk_hi > pk_lo else 1.0
    n_filas = 8
    n_cols = len(resultados)

    for fila_n in range(n_filas, 0, -1):
        sup = pk_lo + rango * fila_n / n_filas
        inf = pk_lo + rango * (fila_n - 1) / n_filas
        etiq = f"{sup:.3f}"
        linea = f"  {etiq:>7} │"
        for r in resultados:
            dp_aqui = inf <= r["pk_dp_mean"] < sup
            gr_aqui = inf <= r["pk_greedy_mean"] < sup
            if dp_aqui and gr_aqui:
                linea += "✦"
            elif dp_aqui:
                linea += "·"
            elif gr_aqui:
                linea += "×"
            else:
                linea += " "
        print(linea)
    print(f"          └{'─' * n_cols}")

    sigma_labels = "  ".join(f"{s:.2f}" for s in sigmas)
    print(f"          σ: {sigma_labels}")
    print(f"  Leyenda: · = DP   × = Greedy   ✦ = coinciden")

    return resultados


# ══════════════════════════════════════════════════════════════════════════════
# Simulación 3 — Complejidad empírica
# ══════════════════════════════════════════════════════════════════════════════

def sim_complexity(n_values=None, L_values=None):
    """
    Verifica empíricamente la complejidad O(n·L) del sistema.

    Método:
      1. Monkey-patch de evaluar_cohesion: reemplaza la función real del módulo
         segmentator por un mock que incrementa un contador y retorna 0.7.
         Esto permite contar llamadas exactas sin consumir la API.
      2. Se llama a construir_matriz_cohesion con n fragmentos ficticios y
         distintos L. El mock cuenta cada (i,j) par evaluado.
      3. Se compara el conteo real con la fórmula teórica:
           L=∞  → n*(n+1)/2                   [cuadrático]
           L<∞  → sum(min(L, n-i) for i in 0..n-1)  [lineal para n>>L]
      4. Se mide t_matriz (construir C) y t_DP (ejecutar DP sobre C lista).
         El ratio t_matriz/t_DP muestra que incluso sin API real (solo overhead
         de Python), construir C domina el tiempo. Con API real (~2s/llamada)
         la diferencia es de varios órdenes de magnitud.

    Resultado clave: L=5 reduce las llamadas en ~70% para n=30, haciendo el
    sistema viable con APIs de pago.
    """
    if n_values is None:
        n_values = [5, 8, 10, 12, 15, 20, 30]
    if L_values is None:
        L_values = [None, 3, 5, 8]

    print(f"\n{'═'*72}")
    print(f"  SIMULACIÓN 4 — Complejidad empírica (mock LLM, sin llamadas reales)")
    print(f"{'═'*72}\n")

    print(f"  {'n':>4}  {'L':>5}  {'real':>8}  {'teórica':>8}  {'ok':>4}  "
          f"{'t_matriz':>10}  {'t_DP':>10}  {'ratio t':>9}")
    print(f"  {'─'*70}")

    # ── Mock LLM ──────────────────────────────────────────────────────────────
    _contador = [0]

    def _mock_cohesion(fragmentos, modelo=None):
        _contador[0] += 1
        return 0.7

    original_fn = _seg_module.evaluar_cohesion
    _seg_module.evaluar_cohesion = _mock_cohesion

    resultados = []
    try:
        for n in n_values:
            fragmentos = [f"F{i}" for i in range(n)]

            for L in L_values:
                _contador[0] = 0

                t0 = time.perf_counter()
                C = construir_matriz_cohesion(
                    fragmentos,
                    max_longitud_segmento=L,
                    verbose=False,
                )
                t_mat = time.perf_counter() - t0

                llamadas_real = _contador[0]
                L_ef = L if L is not None else n
                llamadas_teorica = sum(min(L_ef, n - i) for i in range(n))
                ok = "✓" if llamadas_real == llamadas_teorica else "✗"

                t0 = time.perf_counter()
                dp_segmentar(fragmentos, C, lamda=0.5)
                t_dp = time.perf_counter() - t0

                ratio_t = t_mat / t_dp if t_dp > 1e-9 else float("inf")
                L_str = str(L) if L is not None else "∞"
                ratio_str = f"{ratio_t:.0f}×" if ratio_t < 1e6 else ">1M×"

                print(f"  {n:>4}  {L_str:>5}  {llamadas_real:>8}  {llamadas_teorica:>8}  "
                      f"{ok:>4}  {t_mat*1000:>8.3f}ms  {t_dp*1000:>8.4f}ms  {ratio_str:>9}")

                resultados.append({
                    "n": n, "L": L,
                    "llamadas_real": llamadas_real,
                    "llamadas_teorica": llamadas_teorica,
                    "t_matrix_ms": t_mat * 1000,
                    "t_dp_ms": t_dp * 1000,
                })
    finally:
        _seg_module.evaluar_cohesion = original_fn

    # ── Tabla de reducción: L=5 vs sin límite ─────────────────────────────────
    print(f"\n  Reducción de llamadas: L=5 vs sin límite (L=∞)\n")
    print(f"  {'n':>4}  {'L=∞':>8}  {'L=5':>8}  {'reducción':>12}  {'factor':>8}")
    print(f"  {'─'*46}")
    for n in n_values:
        sin = next((r for r in resultados if r["n"] == n and r["L"] is None), None)
        con = next((r for r in resultados if r["n"] == n and r["L"] == 5), None)
        if sin and con and con["llamadas_real"] > 0:
            factor = sin["llamadas_real"] / con["llamadas_real"]
            reduccion = (1 - con["llamadas_real"] / sin["llamadas_real"]) * 100
            print(f"  {n:>4}  {sin['llamadas_real']:>8}  {con['llamadas_real']:>8}  "
                  f"{reduccion:>10.1f}%  {factor:>8.2f}×")

    # ── Verificación O(n²) ────────────────────────────────────────────────────
    print(f"\n  Verificación O(n²) sin límite — comparar con n*(n+1)/2\n")
    print(f"  {'n':>4}  {'real':>8}  {'n*(n+1)/2':>10}  {'match':>6}")
    print(f"  {'─'*34}")
    for r in resultados:
        if r["L"] is None:
            n = r["n"]
            esperado = n * (n + 1) // 2
            match = "✓" if r["llamadas_real"] == esperado else "✗"
            print(f"  {n:>4}  {r['llamadas_real']:>8}  {esperado:>10}  {match:>6}")

    return resultados


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Simulaciones para el sistema de segmentación",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python3 simulations.py --sim 2 --sintetico
  python3 simulations.py --sim 3 --sintetico --id cocina_vs_deporte
  python3 simulations.py --sim 4
  python3 simulations.py --all --sintetico
  python3 simulations.py --sim 2 --id historia_eventos --cache C_historia.json
        """,
    )
    parser.add_argument("--sim", choices=["2", "3", "4"],
                        help="Simulación a ejecutar")
    parser.add_argument("--all", action="store_true",
                        help="Ejecutar las tres simulaciones")
    parser.add_argument("--id", default="noticias_clima_economia",
                        help="ID de la instancia del dataset (default: noticias_clima_economia)")
    parser.add_argument("--sintetico", action="store_true",
                        help="Usar C sintética block-diagonal (no llama al LLM)")
    parser.add_argument("--cache",
                        help="Ruta JSON para guardar/cargar la matriz C")
    parser.add_argument("--max-longitud", type=int, default=None,
                        dest="max_longitud",
                        help="max_longitud_segmento al construir C (default: sin límite)")
    parser.add_argument("--n-trials", type=int, default=100, dest="n_trials",
                        help="Trials por nivel de σ en simulación 3 (default: 100)")
    parser.add_argument("--lambda-dp", type=float, default=0.5, dest="lambda_dp",
                        help="λ para DP en simulación 3 (default: 0.5)")
    parser.add_argument("--umbral-greedy", type=float, default=0.5,
                        dest="umbral_greedy",
                        help="θ para Greedy en simulación 3 (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semilla aleatoria para reproducibilidad (default: 42)")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar cada llamada al LLM al construir C")
    args = parser.parse_args()

    if not args.sim and not args.all:
        parser.print_help()
        return

    random.seed(args.seed)
    sims = ["2", "3", "4"] if args.all else [args.sim]

    print(f"\n{'█'*62}")
    print(f"  Simulaciones — Sistema de Segmentación Óptima")
    modo = "sintetico" if args.sintetico else ("cache" if args.cache else "LLM real")
    print(f"  Sims: {sims}  |  Instancia: {args.id}  |  Modo C: {modo}")
    print(f"{'█'*62}")

    # Sims 2 y 3 comparten instancia y matriz C
    if "2" in sims or "3" in sims:
        inst = cargar_por_id(args.id)
        C = _obtener_C(inst, args)

        if "2" in sims:
            sim_lambda_sweep(inst, C, verbose=True)

        if "3" in sims:
            sim_noise_robustness(
                inst, C,
                n_trials=args.n_trials,
                lamda=args.lambda_dp,
                umbral=args.umbral_greedy,
            )

    if "4" in sims:
        sim_complexity()

    print("\nSimulaciones completadas.\n")


if __name__ == "__main__":
    main()
