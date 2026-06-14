"""
Demo: Segmentación óptima de contenido
---------------------------------------
Ejecutar:  python demo.py
Requiere:  ANTHROPIC_API_KEY en el entorno
"""

from segmentator import segmentar


# ─── Ejemplo 1: texto de noticias (2 temas claros) ───────────────────────────

fragmentos_noticias = [
    "El cambio climático está acelerando el deshielo de los polos.",
    "Las emisiones de CO₂ alcanzaron un récord histórico en 2024.",
    "Los acuerdos de París buscan limitar el calentamiento a 1.5°C.",
    "La inflación en la eurozona bajó al 2.3% en el último trimestre.",
    "El BCE mantuvo los tipos de interés sin cambios esta semana.",
    "Los mercados bursátiles reaccionaron positivamente a los datos.",
]

print("\n" + "█"*60)
print("  EJEMPLO 1: Noticias mezcladas (clima + economía)")
print("█"*60)

segmentos = segmentar(
    fragmentos_noticias,
    lamda=1.0,
    max_longitud_segmento=4
)


# ─── Ejemplo 2: artículo académico (3 secciones) ─────────────────────────────

fragmentos_articulo = [
    "Las redes neuronales convolucionales surgieron en los años 90.",
    "LeCun demostró su eficacia en reconocimiento de dígitos escritos.",
    "El dataset MNIST se convirtió en el benchmark estándar.",
    "El algoritmo de backpropagation calcula gradientes capa por capa.",
    "El descenso de gradiente actualiza los pesos para minimizar el error.",
    "La tasa de aprendizaje controla el tamaño de cada actualización.",
    "Los transformers superaron a las CNN en tareas de visión en 2021.",
    "ViT divide la imagen en parches y aplica atención sobre ellos.",
]

print("\n" + "█"*60)
print("  EJEMPLO 2: Artículo académico (historia / entrenamiento / arquitectura)")
print("█"*60)

segmentos = segmentar(
    fragmentos_articulo,
    lamda=1.0,
    max_longitud_segmento=4
)