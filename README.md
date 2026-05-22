# 🧠 Ecosistema de Modelos Predictivos en Python

Bienvenido al repositorio central de documentación técnica. Este documento detalla el funcionamiento, la lógica y las matemáticas detrás de los distintos modelos de Inteligencia Artificial (Machine Learning y Deep Learning) construidos para resolver diversos problemas de negocio.

---

## 1. 🏦 Sistema de Riesgo y Tope de Crédito Bancario
**Archivo principal:** `riesgo bancario/main.py`
* **Modelo de IA:** Regresión Logística (Inversa).
* **Datos de Entrada:** `Score_Crediticio`, `Ingresos_Mensuales`, `Deuda_Actual`, `Monto_Prestado`.
* **Lógica del Programa:** Aprende de créditos pasados para encontrar qué variables causan impagos. Calcula métricas como el DTI (Ratio Deuda/Ingreso) y aplica transformaciones logarítmicas al dinero. En lugar de predecir si alguien pagará, fija un límite máximo de riesgo aceptable (ej. 5%) y despeja la ecuación matemática para dictar exactamente cuánto dinero máximo se le puede prestar a un cliente nuevo.
* **Fórmulas Matemáticas:**
  * Probabilidad Sigmoide: $$P(Y=1) = \frac{1}{1 + e^{-z}}$$
  * Combinación Lineal: $$z = \beta_{0} + \beta_{1}(Score) + \beta_{2}\ln(Ingresos) + \beta_{3}(DTI) + \beta_{4}\ln(Monto)$$
  * Despeje del Límite: $$\ln(Limite) = \frac{z_{max} - \beta_{0} - \beta_{1}(Score) - \beta_{2}\ln(Ingresos) - \beta_{3}(DTI)}{\beta_{4}}$$

---

## 2. 📈 Predictor de Probabilidad de Venta
**Archivo principal:** `probabilidad de venta/main.py`
* **Modelo de IA:** Regresión Logística (Directa).
* **Datos de Entrada:** `Score_Interaccion`, `Llamadas_Contestadas`, `Dias_Desde_Contacto`.
* **Lógica del Programa:** Lee la base de datos y estandariza los valores usando `StandardScaler` (para evitar sesgos por magnitud). Entrena el modelo para correlacionar las interacciones previas con los cierres de venta exitosos (`Venta_Cerrada`). Finalmente, extrae la probabilidad continua de éxito y la exporta como un porcentaje legible (Ej: 87.16%).
* **Fórmulas Matemáticas:** Ecuación logística estándar (Sigmoide) que mapea cualquier combinación lineal de interacciones a un valor probabilístico continuo entre 0 y 1.

---

## 3. ✈️ Sistema Recomendador de Vacaciones
**Archivo principal:** `Random Forest/main.py`
* **Modelo de IA:** Bosque Aleatorio (Random Forest Classifier).
* **Datos de Entrada:** `Costo_USD`, `Dias_Minimos`, `Clima_Score`, `Aventura`, `Playa`, `Cultura`.
* **Lógica del Programa:** Opera en dos fases. Primero, actúa como un "filtro duro" descartando destinos que superen el presupuesto o los días libres del usuario. Segundo, utiliza un Random Forest entrenado con el historial de gustos del usuario para predecir un porcentaje de "Match" o afinidad con los destinos sobrevivientes.
* **Fórmulas Matemáticas:** Crea múltiples árboles de decisión aleatorios. Utiliza promedios de reducción de *Entropía* o *Índice Gini* en cada nodo para combinar los "votos" de todos los árboles en una predicción final robusta.

---

## 4. 🎓 Sistema de Evaluación y Contratación de Docentes
**Archivo principal:** `evaluacion_docentes/main.py`
* **Modelo de IA:** Bosque Aleatorio (Random Forest Classifier) con balanceo de clases.
* **Datos de Entrada:** `Exp_Docente_Anos`, `Exp_Industria_Anos`, `Puntaje_Clase_Muestra`, `Claridad_Exposicion`, `Puntaje_Empatia`, `Minutos_Retraso`, `Nivel_Academico`.
* **Lógica del Programa:** Convierte el nivel académico a una escala numérica ordinal. Entrena el ensamble de árboles aislando una porción de datos para validación interna. Evalúa a los nuevos candidatos y emite un veredicto definitivo ("CONTRATAR" o "RECHAZAR"), incluyendo la probabilidad estadística de éxito en sus primeros 6 meses.

---

## 5. 🍽️ Recomendador de Acompañamiento en Restaurante
**Archivo principal:** `Arbol_restaurante/main.py`
* **Modelo de IA:** Árbol de Decisión Simbólico (DecisionTreeClassifier).
* **Datos de Entrada:** `Platillo_Principal`, `Horario`, `Clima`, `Dia_Semana`.
* **Lógica del Programa:** Utiliza `LabelEncoder` para traducir temporalmente texto a identificadores numéricos. El algoritmo busca patrones históricos para sugerir la bebida perfecta. Despliega un árbol de hasta 5 niveles de profundidad que hace preguntas secuenciales (ej. ¿Hace frío? ¿Pidió carne?) para descartar opciones hasta llegar a la bebida que hace "match".
* **Fórmulas Matemáticas (CART):**
  * Entropía (Desorden): $$H(S) = -\sum p_{i}\log_{2}(p_{i})$$
  * Ganancia de Información: $$IG(S,A) = H(S) - \sum \frac{|S_{v}|}{|S|}H(S_{v})$$

---

## 6. 🎵 Procesador Musical y Recomendador KNN
**Archivo principal:** `procesador_knn_musica/procesador_knn_musica.py`
* **Modelo de IA:** K-Nearest Neighbors (Clasificador y Búsqueda Espacial).
* **Datos de Entrada:** `Bailabilidad`, `Energia`, `Tempo`, `Valencia`.
* **Lógica del Programa:** Normaliza las variables acústicas a una escala de 0 a 1 (`MinMaxScaler`). Ejecuta dos procesos: uno para predecir el "Género" basándose en los 3 vecinos más cercanos, y un buscador que devuelve los títulos de las 3 canciones del catálogo que suenan más parecido al track analizado. Aplica estilos estéticos de formato en Excel.
* **Fórmulas Matemáticas:** Utiliza la **Similitud Coseno** ($$\cos(\theta)$$), midiendo el ángulo entre los vectores de atributos musicales en lugar de su simple distancia euclidiana.

---

## 7. 🎒 Predictor de Abandono Estudiantil
**Archivo principal:** `Abandono_estudiantes/main.py`
* **Modelo de IA:** Máquina de Vectores de Soporte (SVC con Kernel RBF).
* **Datos de Entrada:** `Asistencia_Pct`, `Promedio`, `Ayuda_Financiera`, `Horas_Trabajo_Semana`.
* **Lógica del Programa:** Lee los datos y estandariza las variables. Aprende trazando una frontera imaginaria (hiperplano) entre alumnos graduados y desertores históricos. Analiza al nuevo estudiante y determina de qué lado cayó y su distancia a la frontera, traduciéndolo en una `Probabilidad_Abandono_Pct` con alertas de riesgo (Alto, Medio, Bajo).
* **Fórmulas Matemáticas:**
  * Hiperplano: $$w^T \phi(x) + b = 0$$
  * Kernel Trick (RBF): $$K(x_i,x_j) = \exp(-\gamma ||x_i-x_j||^2)$$
  * Escalado de Platt: $$P(y=1|x) = \frac{1}{1 + \exp(A f(x)+B)}$$

---

## 8. 📊 Proyección Multidimensional de Empleados (3 Meses)
**Archivo principal:** `3meses_empleados/main.py`
* **Modelo de IA:** Red Neuronal Artificial (MLPRegressor Multisalida).
* **Datos de Entrada:** `Edad`, `Experiencia_Anos`, `Nivel_Estudios`, `Puesto_Postulado`, `Puntaje_Psicometrico`, `Examen_Tecnico`.
* **Lógica del Programa:** Integra un `Pipeline` con `OneHotEncoder` para texto y `StandardScaler` para números. La red neuronal aprende relaciones complejas y arroja **3 salidas simultáneas**, proyectando qué calificación de desempeño tendrá el candidato en el Mes 1, Mes 2 y Mes 3 de forma nativa.
* **Fórmulas Matemáticas:** Propagación hacia adelante usando pesos sinápticos ajustados mediante el optimizador *ADAM*. Capas ocultas con función de activación no lineal ReLU ($$f(x) = \max(0, x)$$).

---

## 9. 💰 Tabulador Inteligente de Primer Sueldo
**Archivo principal:** `primer sueldo/main.py`
* **Modelo de IA:** Naive Bayes Categórico (CategoricalNB).
* **Datos de Entrada:** `Ingles`, `Certificaciones`, `Stack` tecnológico, `Experiencia`.
* **Lógica del Programa:** Maneja texto puro en CVs convirtiendo palabras en índices (`OrdinalEncoder`). Calcula la frecuencia de variables pasadas, estimando qué combinaciones de habilidades garantizan un estrato salarial ("Más de $18,000", "Menos de $10,000").
* **Fórmulas Matemáticas:** **Teorema de Bayes**. Es "Naive" porque asume matemáticamente que todas las habilidades aportan al sueldo de forma independiente:
  $$P(\text{Sueldo} | \text{Perfil}) \propto P(\text{Perfil} | \text{Sueldo}) \cdot P(\text{Sueldo})$$
