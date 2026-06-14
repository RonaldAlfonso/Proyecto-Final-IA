"""
Dataset de instancias de prueba para segmentación óptima de contenido.

Cada instancia contiene:
  - id                    : identificador único
  - descripcion           : descripción del contenido
  - dominio               : categoría temática
  - fragmentos            : lista de fragmentos a segmentar
  - segmentacion_esperada : lista de listas de índices (ground-truth)
  - num_segmentos_esperados: número de segmentos anotados a mano
"""

INSTANCIAS = [

    # ──────────────────────────────────────────────────────────────────────────
    # 1. Noticias mezcladas: clima (0-2) + economía (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "noticias_clima_economia",
        "descripcion": "Noticias de prensa: cambio climático y mercados financieros",
        "dominio": "periodismo",
        "fragmentos": [
            "El cambio climático está acelerando el deshielo de los polos ártico y antártico.",
            "Las emisiones globales de CO₂ alcanzaron un récord histórico en 2024.",
            "Los acuerdos de París buscan limitar el calentamiento global a 1.5 °C.",
            "La inflación en la eurozona descendió al 2.3 % en el último trimestre.",
            "El BCE mantuvo los tipos de interés sin cambios tras su reunión de mayo.",
            "Los mercados bursátiles reaccionaron positivamente a los datos macroeconómicos.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 2. Artículo académico: historia CNN (0-2) + entrenamiento (3-5) + transformers (6-7)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "articulo_deep_learning",
        "descripcion": "Artículo sobre deep learning: historia, optimización y transformers",
        "dominio": "ciencia",
        "fragmentos": [
            "Las redes neuronales convolucionales surgieron en los años noventa del siglo XX.",
            "Yann LeCun demostró su eficacia en reconocimiento de dígitos escritos a mano.",
            "El dataset MNIST se convirtió en el benchmark estándar de la época.",
            "El algoritmo de backpropagation calcula gradientes capa a capa hacia atrás.",
            "El descenso de gradiente actualiza los pesos para minimizar la función de pérdida.",
            "La tasa de aprendizaje controla el tamaño de cada actualización de pesos.",
            "Los transformers superaron a las CNN en tareas de visión por computador en 2021.",
            "ViT divide la imagen en parches y aplica mecanismos de atención sobre ellos.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 3. Mezcla cocina + deporte: paella (0-3) + natación (4-7)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "cocina_vs_deporte",
        "descripcion": "Fragmentos intercalados de gastronomía y técnicas de natación",
        "dominio": "mixto",
        "fragmentos": [
            "La paella valenciana lleva arroz, pollo, conejo y judías verdes.",
            "El sofrito de tomate y pimiento es la base aromática del plato.",
            "El caldo se añade en proporción doble al volumen de arroz.",
            "El socarrat es la capa crujiente que se forma en el fondo de la paella.",
            "El estilo crol es la técnica de natación más rápida en competición.",
            "La patada de crol parte de la cadera y mantiene las piernas rectas.",
            "La respiración bilateral mejora el equilibrio y la eficiencia en el agua.",
            "El viraje en T permite cambiar de dirección sin perder velocidad.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 4. Programación: variables/tipos (0-2) + POO (3-5) + algoritmos ordenación (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "programacion_conceptos",
        "descripcion": "Conceptos de programación: tipos de datos, POO y algoritmos",
        "dominio": "informática",
        "fragmentos": [
            "Una variable es un espacio en memoria que almacena un valor con nombre.",
            "Los tipos primitivos incluyen enteros, flotantes, booleanos y caracteres.",
            "El tipado estático obliga a declarar el tipo de cada variable en tiempo de compilación.",
            "Una clase define atributos y métodos que comparten todos sus objetos instanciados.",
            "La herencia permite que una subclase reutilice el comportamiento de su superclase.",
            "El polimorfismo hace que el mismo método se comporte distinto según el objeto receptor.",
            "Bubble sort compara pares adyacentes e intercambia los elementos fuera de orden.",
            "Merge sort divide el array a la mitad, ordena cada parte y luego las fusiona.",
            "Quicksort elige un pivote y redistribuye los elementos a cada lado de él.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 5. Historia: Revolución Francesa (0-3) + Segunda Guerra Mundial (4-7)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "historia_eventos",
        "descripcion": "Fragmentos históricos: Revolución Francesa y Segunda Guerra Mundial",
        "dominio": "historia",
        "fragmentos": [
            "La Revolución Francesa estalló en 1789 con la toma de la Bastilla.",
            "Los principios de libertad, igualdad y fraternidad guiaron el movimiento.",
            "El reinado del Terror supuso miles de ejecuciones en la guillotina.",
            "Napoleón Bonaparte ascendió al poder como resultado del caos revolucionario.",
            "La Segunda Guerra Mundial comenzó en 1939 con la invasión nazi de Polonia.",
            "El desembarco de Normandía en 1944 marcó el inicio de la liberación de Europa.",
            "La conferencia de Yalta redibujó las fronteras del mundo de posguerra.",
            "Las bombas atómicas sobre Hiroshima y Nagasaki precipitaron la rendición de Japón.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 6. Biología: fotosíntesis (0-2) + mitosis (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "biologia_procesos",
        "descripcion": "Procesos biológicos: fotosíntesis y división celular por mitosis",
        "dominio": "biología",
        "fragmentos": [
            "La fotosíntesis convierte dióxido de carbono y agua en glucosa usando luz solar.",
            "Los cloroplastos contienen clorofila, el pigmento que absorbe la energía lumínica.",
            "La fase luminosa produce ATP y NADPH que alimentan el ciclo de Calvin.",
            "La mitosis es el proceso de división celular que genera dos células hijas idénticas.",
            "En la profase, los cromosomas se condensan y el huso mitótico comienza a formarse.",
            "La citocinesis divide el citoplasma y completa la separación de las dos células.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 7. Filosofía: epistemología (0-2) + ética (3-5) + estética (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "filosofia_ramas",
        "descripcion": "Ramas de la filosofía: epistemología, ética y estética",
        "dominio": "filosofía",
        "fragmentos": [
            "La epistemología estudia el origen, la naturaleza y los límites del conocimiento.",
            "Descartes propuso la duda metódica como punto de partida para el conocimiento cierto.",
            "El empirismo sostiene que todo conocimiento proviene de la experiencia sensorial.",
            "La ética reflexiona sobre qué acciones son moralmente correctas o incorrectas.",
            "El imperativo categórico de Kant exige actuar solo según máximas universalizables.",
            "El utilitarismo evalúa las acciones por la cantidad de bienestar que producen.",
            "La estética analiza la naturaleza de la belleza y la experiencia artística.",
            "Kant distingue entre el juicio de gusto y el juicio de conocimiento objetivo.",
            "El arte contemporáneo desafía la noción clásica de belleza como armonía formal.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 8. Viajes: Barcelona (0-2) + Tokio (3-5) + El Cairo (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "ciudades_del_mundo",
        "descripcion": "Descripción de tres ciudades: Barcelona, Tokio y El Cairo",
        "dominio": "geografía",
        "fragmentos": [
            "Barcelona es conocida por la arquitectura modernista de Antoni Gaudí.",
            "Las Ramblas es el paseo más famoso de la ciudad, lleno de vida a cualquier hora.",
            "El barrio Gótico conserva calles medievales en el corazón de la ciudad condal.",
            "Tokio es la ciudad más poblada del mundo, con más de treinta millones de habitantes.",
            "El distrito de Shibuya alberga uno de los cruces peatonales más concurridos del planeta.",
            "La cocina japonesa en Tokio va desde ramen callejero hasta alta gastronomía con estrellas.",
            "El Cairo es la capital de Egipto y la ciudad más grande del continente africano.",
            "Las pirámides de Giza se elevan en las afueras de la ciudad, a orillas del Nilo.",
            "El bazar Khan el-Khalili es uno de los mercados tradicionales más antiguos de Oriente Medio.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # GRUPO A — Nuevos dominios (instancias 9-18)
    # ══════════════════════════════════════════════════════════════════════════

    # ──────────────────────────────────────────────────────────────────────────
    # 9. Medicina: sistema cardiovascular (0-2) + sistema respiratorio (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "medicina_sistemas",
        "descripcion": "Sistemas del cuerpo humano: cardiovascular y respiratorio",
        "dominio": "medicina",
        "fragmentos": [
            "El corazón bombea sangre oxigenada a todo el cuerpo a través de las arterias.",
            "La presión arterial mide la fuerza con la que la sangre empuja las paredes vasculares.",
            "El colesterol elevado favorece la formación de placas en las arterias coronarias.",
            "Los pulmones intercambian oxígeno y dióxido de carbono a través de los alveolos.",
            "La capacidad pulmonar total en un adulto es de aproximadamente seis litros de aire.",
            "El asma provoca inflamación de las vías aéreas y dificulta la respiración.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 10. Derecho: civil (0-2) + penal (3-5) + constitucional (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "derecho_ramas",
        "descripcion": "Ramas del derecho: civil, penal y constitucional",
        "dominio": "derecho",
        "fragmentos": [
            "El derecho civil regula las relaciones entre particulares, como contratos y herencias.",
            "La compraventa es el contrato más habitual y exige acuerdo sobre precio y cosa.",
            "El derecho de familia abarca el matrimonio, la filiación y el régimen de bienes.",
            "El derecho penal define los delitos y establece las penas correspondientes.",
            "El principio de legalidad exige que ninguna conducta sea punible sin ley previa.",
            "La presunción de inocencia obliga al Estado a probar la culpabilidad del acusado.",
            "La Constitución es la norma suprema que organiza los poderes del Estado.",
            "El Tribunal Constitucional vela por la conformidad de las leyes con la Carta Magna.",
            "Los derechos fundamentales limitan la actuación del poder público frente al ciudadano.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 11. Música: jazz (0-2) + rock clásico (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "musica_generos",
        "descripcion": "Géneros musicales: jazz y rock clásico",
        "dominio": "música",
        "fragmentos": [
            "El jazz nació a principios del siglo XX en Nueva Orleans a partir del blues y el ragtime.",
            "La improvisación es el elemento central del jazz, donde cada actuación es única.",
            "Miles Davis revolucionó el género con álbumes como Kind of Blue y Bitches Brew.",
            "El rock clásico surgió en los años 60 con bandas como The Beatles y The Rolling Stones.",
            "La guitarra eléctrica con distorsión es el instrumento icónico del rock clásico.",
            "Led Zeppelin combinó blues, hard rock y elementos folk en una sonoridad única.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 12. Astronomía: planetas (0-2) + estrellas (3-5) + galaxias (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "astronomia_objetos",
        "descripcion": "Objetos del universo: planetas, estrellas y galaxias",
        "dominio": "astronomía",
        "fragmentos": [
            "Los planetas del sistema solar orbitan alrededor del Sol en trayectorias elípticas.",
            "Júpiter es el planeta más grande y su gran mancha roja es una tormenta centenaria.",
            "Los planetas rocosos como la Tierra tienen núcleos metálicos y superficies sólidas.",
            "Las estrellas son esferas de plasma que generan energía mediante fusión nuclear.",
            "El ciclo de vida de una estrella masiva termina en una supernova y deja una estrella de neutrones.",
            "La luminosidad de una estrella depende de su masa, temperatura y etapa evolutiva.",
            "Las galaxias son sistemas de miles de millones de estrellas unidas por la gravedad.",
            "La Vía Láctea es una galaxia espiral barrada con un agujero negro supermasivo en el centro.",
            "La expansión del universo aleja las galaxias entre sí a una velocidad creciente.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 13. Economía: macroeconomía (0-2) + microeconomía (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "economia_ramas",
        "descripcion": "Ramas de la economía: macroeconomía y microeconomía",
        "dominio": "economía",
        "fragmentos": [
            "La macroeconomía estudia el comportamiento agregado de una economía nacional.",
            "El PIB mide el valor total de bienes y servicios producidos en un país en un año.",
            "La política monetaria controla la oferta de dinero para estabilizar la inflación.",
            "La microeconomía analiza las decisiones de consumidores y empresas individuales.",
            "La ley de oferta y demanda establece que el precio sube cuando la demanda supera la oferta.",
            "La elasticidad precio mide cuánto varía la demanda de un bien ante un cambio en su precio.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 14. Arte: impresionismo (0-2) + cubismo (3-5) + surrealismo (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "arte_movimientos",
        "descripcion": "Movimientos artísticos: impresionismo, cubismo y surrealismo",
        "dominio": "arte",
        "fragmentos": [
            "El impresionismo surgió en Francia en el siglo XIX con Monet, Renoir y Degas.",
            "Los impresionistas capturaban la luz y el movimiento con pinceladas sueltas y colores vivos.",
            "La serie de nenúfares de Monet explora cómo cambia la percepción según la luz del día.",
            "El cubismo descompone los objetos en formas geométricas vistas desde múltiples ángulos.",
            "Picasso y Braque desarrollaron el cubismo analítico y sintético entre 1908 y 1914.",
            "Las señoritas de Aviñón de Picasso rompió con la perspectiva renacentista tradicional.",
            "El surrealismo exploró el inconsciente y los sueños como fuente de creación artística.",
            "Salvador Dalí usaba imágenes hipnóticas y precisas para representar mundos oníricos.",
            "El método paranoico-crítico de Dalí buscaba provocar alucinaciones voluntarias controladas.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 15. Literatura: narrativa (0-2) + poesía (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "literatura_generos",
        "descripcion": "Géneros literarios: narrativa y poesía",
        "dominio": "literatura",
        "fragmentos": [
            "La novela es el género narrativo más extenso y permite desarrollar tramas complejas.",
            "El narrador omnisciente conoce los pensamientos de todos los personajes de la historia.",
            "El realismo mágico mezcla elementos cotidianos y fantásticos de forma natural.",
            "La poesía condensa el lenguaje para crear imágenes y emociones con máxima economía.",
            "El soneto es una forma poética de catorce versos divididos en dos cuartetos y dos tercetos.",
            "La métrica y la rima aportan musicalidad al poema y refuerzan su carga expresiva.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 16. Deportes de equipo: fútbol (0-3) + baloncesto (4-7)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "deportes_equipo",
        "descripcion": "Deportes de equipo: fútbol y baloncesto",
        "dominio": "deporte",
        "fragmentos": [
            "El fútbol es el deporte más popular del mundo con más de cuatro mil millones de seguidores.",
            "La regla del fuera de juego impide que un atacante esté detrás de la última línea defensiva.",
            "La Liga de Campeones reúne a los mejores clubes europeos en una competición eliminatoria.",
            "El portero es el único jugador que puede tocar el balón con las manos dentro del área.",
            "El baloncesto fue inventado por James Naismith en 1891 usando cestas de melocotones.",
            "Un triple vale tres puntos y se lanza desde detrás de la línea de seis metros veinticinco.",
            "La NBA es la liga profesional más importante del mundo, con treinta franquicias.",
            "El cronómetro de posesión obliga a cada equipo a lanzar a canasta en veinticuatro segundos.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 17. Arquitectura: gótico (0-2) + barroco (3-5) + modernismo (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "arquitectura_estilos",
        "descripcion": "Estilos arquitectónicos: gótico, barroco y modernismo catalán",
        "dominio": "arquitectura",
        "fragmentos": [
            "La arquitectura gótica se caracteriza por el arco ojival y las bóvedas de crucería.",
            "Los arbotantes permiten elevar los muros y abrir grandes ventanales con vidrieras.",
            "La catedral de Chartres es uno de los ejemplos más completos del gótico francés.",
            "El barroco busca el movimiento, el dramatismo y la riqueza ornamental en sus fachadas.",
            "Bernini diseñó la columnata de la Plaza de San Pedro como un abrazo simbólico a los fieles.",
            "La luz y la sombra son herramientas expresivas fundamentales en la arquitectura barroca.",
            "El modernismo catalán rechaza las líneas rectas y abraza las formas orgánicas de la naturaleza.",
            "Gaudí usó la catenaria invertida para calcular estructuras resistentes sin usar cemento.",
            "La cerámica trencadís recubre las superficies curvas del Park Güell con colores vivos.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 18. Química: orgánica (0-2) + inorgánica (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "quimica_ramas",
        "descripcion": "Ramas de la química: orgánica e inorgánica",
        "dominio": "química",
        "fragmentos": [
            "La química orgánica estudia los compuestos basados en cadenas de átomos de carbono.",
            "Los hidrocarburos son la base de los combustibles fósiles y los plásticos modernos.",
            "Las reacciones de sustitución nucleófila reemplazan un grupo funcional por otro.",
            "La química inorgánica estudia los compuestos que no tienen carbono como elemento central.",
            "Los metales de transición forman complejos de coordinación con colores característicos.",
            "Las reacciones redox implican transferencia de electrones entre oxidante y reductor.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # GRUPO B — Más instancias en dominios ya existentes (instancias 19-24)
    # ══════════════════════════════════════════════════════════════════════════

    # ──────────────────────────────────────────────────────────────────────────
    # 19. Noticias: salud pública (0-2) + política exterior (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "noticias_salud_politica",
        "descripcion": "Noticias de prensa: salud pública y política exterior",
        "dominio": "periodismo",
        "fragmentos": [
            "La OMS alertó sobre un nuevo brote de gripe aviar en el sureste asiático.",
            "Las autoridades sanitarias recomiendan actualizar la vacunación antigripal este otoño.",
            "El sistema de vigilancia epidemiológica detectó un aumento en casos de hepatitis A.",
            "La cumbre del G7 concluyó sin acuerdo sobre nuevas sanciones al régimen norcoreano.",
            "El ministro de Exteriores viajó a Bruselas para negociar el nuevo pacto migratorio.",
            "Las tensiones en el estrecho de Taiwán vuelven a poner en alerta a los aliados del Pacífico.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 20. Física: mecánica clásica (0-2) + relatividad (3-5) + cuántica (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "fisica_teorias",
        "descripcion": "Teorías físicas: mecánica clásica, relatividad y mecánica cuántica",
        "dominio": "ciencia",
        "fragmentos": [
            "La mecánica clásica de Newton describe el movimiento de objetos a escala humana.",
            "La segunda ley de Newton establece que la fuerza es igual a la masa por la aceleración.",
            "La conservación de la energía mecánica rige el movimiento de péndulos y proyectiles.",
            "La relatividad especial de Einstein postula que la velocidad de la luz es constante.",
            "La equivalencia entre masa y energía se expresa en la ecuación E igual a mc al cuadrado.",
            "El tiempo transcurre más lentamente para los objetos en movimiento o en campos gravitatorios intensos.",
            "La mecánica cuántica describe el comportamiento de partículas a escala subatómica.",
            "El principio de incertidumbre de Heisenberg impide conocer posición y momento de forma exacta.",
            "La dualidad onda-partícula muestra que los electrones se comportan como ondas en experimentos de doble rendija.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 21. Programación web: frontend (0-2) + backend (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "programacion_web",
        "descripcion": "Desarrollo web: tecnologías frontend y backend",
        "dominio": "informática",
        "fragmentos": [
            "HTML define la estructura semántica de una página web mediante etiquetas anidadas.",
            "CSS controla el estilo visual separando presentación de contenido en el navegador.",
            "JavaScript permite manipular el DOM para crear interfaces dinámicas e interactivas.",
            "El backend procesa las peticiones del cliente y accede a la base de datos del servidor.",
            "Una API REST expone recursos a través de endpoints HTTP con verbos GET, POST y DELETE.",
            "Los ORM mapean tablas de base de datos a objetos del lenguaje de programación.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 22. Historia antigua: Roma (0-3) + Grecia clásica (4-7)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "historia_antigua",
        "descripcion": "Civilizaciones antiguas: Imperio Romano y Grecia Clásica",
        "dominio": "historia",
        "fragmentos": [
            "El Imperio Romano en su apogeo se extendía desde Britania hasta Mesopotamia.",
            "El Senado romano era la institución más influyente de la República antes de los emperadores.",
            "Las legiones romanas eran el ejército más organizado y disciplinado de la Antigüedad.",
            "Julio César cruzó el Rubicón en el 49 a.C. desencadenando la guerra civil romana.",
            "La democracia ateniense permitía a los ciudadanos libres votar en la Asamblea del Ágora.",
            "Sócrates fue condenado a muerte en Atenas por corromper a la juventud y no venerar a los dioses.",
            "Los Juegos Olímpicos de la Antigüedad se celebraban cada cuatro años en honor a Zeus.",
            "La batalla de Maratón en 490 a.C. frenó la invasión persa y salvó la democracia griega.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 23. Biología: ecosistema marino (0-2) + ecosistema terrestre (3-5)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "biologia_ecosistemas",
        "descripcion": "Ecosistemas: marino y terrestre",
        "dominio": "biología",
        "fragmentos": [
            "Los arrecifes de coral albergan el 25% de todas las especies marinas conocidas.",
            "El plancton es la base de la cadena trófica oceánica y produce la mitad del oxígeno terrestre.",
            "Las corrientes marinas regulan el clima global transportando calor entre los océanos.",
            "El bosque tropical lluvioso es el ecosistema terrestre con mayor biodiversidad del planeta.",
            "Los depredadores apicales regulan las poblaciones y mantienen el equilibrio del ecosistema.",
            "El ciclo del nitrógeno permite que las plantas absorban este elemento esencial del suelo.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 24. Ciudades: Buenos Aires (0-2) + Ciudad de México (3-5) + Lima (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "ciudades_latinoamerica",
        "descripcion": "Capitales de Latinoamérica: Buenos Aires, Ciudad de México y Lima",
        "dominio": "geografía",
        "fragmentos": [
            "Buenos Aires es conocida como el París de Sudamérica por su arquitectura europea.",
            "El tango nació en los conventillos del Río de la Plata a finales del siglo XIX.",
            "La Avenida 9 de Julio es una de las avenidas más anchas del mundo con veinte carriles.",
            "Ciudad de México fue fundada sobre el lago Texcoco por los aztecas en el año 1325.",
            "El Zócalo es la plaza principal de la ciudad y una de las más grandes del planeta.",
            "La contaminación y el tráfico de Ciudad de México son consecuencia de sus veintiún millones de habitantes.",
            "Lima es la capital de Perú y concentra más de la mitad de la actividad económica del país.",
            "La gastronomía peruana con platos como el ceviche y el lomo saltado tiene fama mundial.",
            "Los acantilados de Miraflores ofrecen vistas al Océano Pacífico desde el centro de Lima.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # GRUPO C — Instancias difíciles: fronteras semánticas borrosas (25-28)
    # ══════════════════════════════════════════════════════════════════════════

    # ──────────────────────────────────────────────────────────────────────────
    # 25. DIFÍCIL: machine learning (0-3) + estadística clásica (4-7)
    #     Ambos usan modelos matemáticos sobre datos → vocabulario solapado
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "ml_vs_estadistica",
        "descripcion": "[DIFÍCIL] Machine learning vs estadística clásica — vocabulario solapado",
        "dominio": "difícil",
        "fragmentos": [
            "Las redes neuronales aprenden representaciones jerárquicas de los datos de entrenamiento.",
            "El descenso de gradiente ajusta los pesos del modelo minimizando la función de pérdida.",
            "El sobreajuste ocurre cuando el modelo memoriza el conjunto de entrenamiento sin generalizar.",
            "La regularización L2 penaliza pesos grandes para reducir la complejidad del modelo.",
            "El contraste de hipótesis decide si rechazar la hipótesis nula con un nivel de significación.",
            "El p-valor mide la probabilidad de obtener el resultado observado si la hipótesis nula es cierta.",
            "La regresión lineal estima coeficientes que minimizan la suma de cuadrados de los residuos.",
            "El intervalo de confianza al 95% contiene el parámetro verdadero en el 95% de los experimentos.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 26. DIFÍCIL: psicología cognitiva (0-2) + neurociencia (3-5)
    #     Ambas estudian la mente y el comportamiento desde ángulos cercanos
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "psicologia_vs_neurociencia",
        "descripcion": "[DIFÍCIL] Psicología cognitiva vs neurociencia — ciencias de la mente",
        "dominio": "difícil",
        "fragmentos": [
            "La psicología cognitiva estudia procesos mentales como la memoria, la atención y el lenguaje.",
            "Los sesgos cognitivos son errores sistemáticos en el razonamiento humano descritos por Kahneman.",
            "El modelo multicomponente de memoria de Baddeley distingue bucle fonológico y agenda visoespacial.",
            "La neurociencia estudia el sistema nervioso y los mecanismos cerebrales del comportamiento.",
            "Las neuronas se comunican a través de sinapsis liberando neurotransmisores como la dopamina.",
            "La neuroplasticidad permite que el cerebro reorganice sus conexiones en respuesta al aprendizaje.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 27. DIFÍCIL: ecología (0-2) + biología evolutiva (3-5)
    #     Ambas estudian organismos en su entorno natural
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "ecologia_vs_evolucion",
        "descripcion": "[DIFÍCIL] Ecología vs biología evolutiva — organismos y su entorno",
        "dominio": "difícil",
        "fragmentos": [
            "La ecología estudia las interacciones entre los organismos y su entorno físico.",
            "Una cadena trófica muestra cómo fluye la energía desde los productores hasta los consumidores.",
            "El nicho ecológico define el papel funcional que ocupa una especie dentro del ecosistema.",
            "La selección natural favorece a los individuos con rasgos que aumentan su supervivencia.",
            "La especiación ocurre cuando poblaciones aisladas acumulan diferencias genéticas incompatibles.",
            "El registro fósil proporciona evidencia directa de la historia evolutiva de los seres vivos.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5]],
        "num_segmentos_esperados": 2,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 28. DIFÍCIL: economía conductual (0-3) + sociología (4-7)
    #     Ambas estudian el comportamiento humano en contextos sociales
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "economia_conductual_vs_sociologia",
        "descripcion": "[DIFÍCIL] Economía conductual vs sociología — comportamiento humano",
        "dominio": "difícil",
        "fragmentos": [
            "La economía conductual combina psicología y economía para explicar decisiones irracionales.",
            "El efecto anclaje hace que las personas se apoyen demasiado en el primer dato recibido.",
            "Thaler demostró que las pérdidas duelen el doble que lo que satisfacen las ganancias equivalentes.",
            "La aversión a la pérdida lleva a los inversores a mantener activos perdedores más tiempo del racional.",
            "La sociología estudia las estructuras sociales, las instituciones y los grupos humanos.",
            "El capital social de Bourdieu mide el valor de las redes de relaciones de un individuo.",
            "La estratificación social clasifica a los individuos según riqueza, poder y prestigio.",
            "Durkheim explicó el suicidio como un fenómeno social determinado por la integración del individuo.",
        ],
        "segmentacion_esperada": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "num_segmentos_esperados": 2,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # GRUPO D — Instancias con 3-4 segmentos y mayor longitud (29-30)
    # ══════════════════════════════════════════════════════════════════════════

    # ──────────────────────────────────────────────────────────────────────────
    # 29. Medios de comunicación: prensa (0-2) + radio (3-5) + internet (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "medios_comunicacion",
        "descripcion": "Medios de comunicación: prensa escrita, radio e internet",
        "dominio": "comunicación",
        "fragmentos": [
            "La prensa escrita nació con la imprenta de Gutenberg en el siglo XV.",
            "El periodismo de investigación destapa casos de corrupción mediante fuentes confidenciales.",
            "El editorial expresa la posición del medio ante temas de actualidad política o social.",
            "La radio fue el primer medio de comunicación de masas de alcance global e inmediato.",
            "La programación en directo de la radio permite narrar eventos mientras suceden.",
            "El podcast ha revitalizado el consumo de audio con contenido bajo demanda y especializado.",
            "Las redes sociales han democratizado la producción de contenido y acelerado la viralidad.",
            "El algoritmo de los feeds prioriza el contenido que genera más interacción emocional.",
            "La desinformación se propaga más rápido que los desmentidos en entornos digitales.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },

    # ──────────────────────────────────────────────────────────────────────────
    # 30. Transporte: ferroviario (0-2) + aéreo (3-5) + marítimo (6-8)
    # ──────────────────────────────────────────────────────────────────────────
    {
        "id": "transporte_modos",
        "descripcion": "Modos de transporte: ferroviario, aéreo y marítimo",
        "dominio": "ingeniería",
        "fragmentos": [
            "El tren de alta velocidad conecta ciudades a más de trescientos kilómetros por hora.",
            "La infraestructura ferroviaria requiere vías de alta precisión para garantizar la estabilidad.",
            "El AVE español redujo el tiempo entre Madrid y Barcelona de seis horas a dos y media.",
            "Un avión comercial moderno consume entre tres y cinco litros de combustible por kilómetro.",
            "El control de tráfico aéreo coordina miles de vuelos simultáneos desde torres de vigilancia.",
            "El motor turbofán mezcla aire comprimido con combustible para generar el empuje necesario.",
            "Los buques portacontenedores transportan el noventa por ciento del comercio mundial.",
            "El canal de Suez reduce en diez días la ruta entre Europa y Asia evitando rodear África.",
            "Los puertos de Shanghái y Singapur son los más transitados del mundo en volumen de carga.",
        ],
        "segmentacion_esperada": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "num_segmentos_esperados": 3,
    },
]


# ─── Funciones de acceso ──────────────────────────────────────────────────────

def cargar_todas() -> list[dict]:
    """Devuelve todas las instancias del dataset."""
    return INSTANCIAS


def cargar_por_id(instancia_id: str) -> dict:
    """Devuelve una instancia por su id, o lanza KeyError si no existe."""
    for inst in INSTANCIAS:
        if inst["id"] == instancia_id:
            return inst
    raise KeyError(f"Instancia '{instancia_id}' no encontrada en el dataset.")


def cargar_por_dominio(dominio: str) -> list[dict]:
    """Devuelve todas las instancias de un dominio dado."""
    return [inst for inst in INSTANCIAS if inst["dominio"] == dominio]


# ─── Métricas de evaluación ───────────────────────────────────────────────────

def segmentacion_a_etiquetas(segmentacion: list[list], n: int) -> list[int]:
    """
    Convierte una segmentación (lista de listas de índices) en un vector
    de etiquetas de longitud n donde cada posición indica a qué segmento pertenece.

    Ejemplo: [[0,1,2],[3,4,5]] con n=6 → [0,0,0,1,1,1]
    """
    etiquetas = [0] * n
    for seg_id, indices in enumerate(segmentacion):
        for idx in indices:
            etiquetas[idx] = seg_id
    return etiquetas


def segmentos_a_cortes(segmentacion: list[list[str]], fragmentos: list[str]) -> set[int]:
    """
    Dado el resultado del segmentador (listas de textos) y la lista original,
    devuelve el conjunto de índices donde empieza un nuevo segmento (excluye el 0).
    """
    cortes = set()
    pos = 0
    for seg in segmentacion:
        if pos > 0:
            cortes.add(pos)
        pos += len(seg)
    return cortes


def ground_truth_a_cortes(segmentacion_esperada: list[list[int]]) -> set[int]:
    """Convierte el ground-truth (listas de índices) en conjunto de posiciones de corte."""
    cortes = set()
    pos = 0
    for grupo in segmentacion_esperada:
        if pos > 0:
            cortes.add(pos)
        pos += len(grupo)
    return cortes


def pk_score(segmentacion_obtenida: list[list[str]],
             fragmentos: list[str],
             segmentacion_esperada: list[list[int]],
             k: int = None) -> float:
    """
    Métrica Pk: proporción de pares de fragmentos cuya relación de co-segmentación
    difiere entre la hipótesis y el ground-truth.
    Valores más bajos son mejores (0.0 = segmentación perfecta).

    k: tamaño de ventana; por defecto = n / (2 * num_segmentos_esperados)
    """
    n = len(fragmentos)

    # Construir vectores de etiquetas
    gt_cortes = ground_truth_a_cortes(segmentacion_esperada)
    hi_cortes = segmentos_a_cortes(segmentacion_obtenida, fragmentos)

    gt = [0] * n
    hi = [0] * n
    seg_gt = seg_hi = 0
    for i in range(n):
        if i in gt_cortes:
            seg_gt += 1
        if i in hi_cortes:
            seg_hi += 1
        gt[i] = seg_gt
        hi[i] = seg_hi

    if k is None:
        num_segs = len(segmentacion_esperada)
        k = max(1, n // (2 * num_segs))

    errores = 0
    total = 0
    for i in range(n - k):
        mismo_gt = gt[i] == gt[i + k]
        mismo_hi = hi[i] == hi[i + k]
        if mismo_gt != mismo_hi:
            errores += 1
        total += 1

    return errores / total if total > 0 else 0.0


# ─── Utilidad de visualización ────────────────────────────────────────────────

def mostrar_instancia(inst: dict) -> None:
    """Imprime en pantalla el resumen de una instancia."""
    print(f"\n{'─'*60}")
    print(f"  ID      : {inst['id']}")
    print(f"  Dominio : {inst['dominio']}")
    print(f"  Desc    : {inst['descripcion']}")
    print(f"  Frags   : {len(inst['fragmentos'])}")
    print(f"  Segs GT : {inst['num_segmentos_esperados']}")
    print(f"  Ground truth:")
    for i, grupo in enumerate(inst["segmentacion_esperada"]):
        textos = [inst["fragmentos"][idx] for idx in grupo]
        etiqueta = " | ".join(t[:40] + "..." if len(t) > 40 else t for t in textos)
        print(f"    [{i+1}] {etiqueta}")
    print(f"{'─'*60}")


# ─── main: muestra resumen del dataset ───────────────────────────────────────

if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  DATASET — Segmentación óptima de contenido")
    print(f"  {len(INSTANCIAS)} instancias  |  dominios: "
          + ", ".join(sorted({i['dominio'] for i in INSTANCIAS})))
    print(f"{'='*60}")
    for inst in INSTANCIAS:
        mostrar_instancia(inst)
