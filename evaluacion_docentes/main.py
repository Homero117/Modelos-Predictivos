import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# =========================================================
# 1. CARGAR LOS DATOS DESDE EL EXCEL
# =========================================================
archivo_excel = 'datos_evaluacion_docentes.xlsx'

# Leer la pestaña de datos históricos (donde el modelo aprende)
df_historico = pd.read_excel(archivo_excel, sheet_name='Historico_Entrenamiento', skiprows=2)
# Leer la pestaña de nuevos candidatos (donde el modelo predice)
df_nuevos = pd.read_excel(archivo_excel, sheet_name='Nuevos_Candidatos', skiprows=2)

# =========================================================
# 2. PROCESAMIENTO DE DATOS (Feature Engineering)
# =========================================================
# Definimos cómo transformar el "Nivel Académico" a números (escala ordinal)
mapa_academico = {'Licenciatura': 1, 'Maestría': 2, 'Doctorado': 3}

# Aplicamos la transformación a ambos DataFrames
df_historico['Nivel_Academico_Num'] = df_historico['Nivel_Academico'].map(mapa_academico)
df_nuevos['Nivel_Academico_Num'] = df_nuevos['Nivel_Academico'].map(mapa_academico)

# Definimos las columnas que el modelo usará para aprender (Features)
# Excluimos "ID", "Nombre" y el texto original del nivel académico
features = [
    'Exp_Docente_Anos', 'Exp_Industria_Anos', 'Puntaje_Clase_Muestra',
    'Claridad_Exposicion', 'Puntaje_Empatia', 'Minutos_Retraso', 
    'Nivel_Academico_Num'
]

X = df_historico[features]
y = df_historico['Exito_6_Meses']

# =========================================================
# 3. ENTRENAMIENTO DEL MODELO (Random Forest)
# =========================================================
# Dividimos una pequeña parte de los datos históricos para validar internamente
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Inicializamos el modelo (usamos class_weight='balanced' por si hay desbalance de 1s y 0s)
modelo = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')

# Entrenamos el modelo con los datos
modelo.fit(X_train, y_train)

# (Opcional) Evaluar qué tan bueno es el modelo internamente
predicciones_test = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones_test)
print(f"Precisión interna del modelo con datos de prueba: {precision * 100:.2f}%\n")

# Extraer la importancia de las variables (qué pesa más en la decisión)
importancias = pd.Series(modelo.feature_importances_, index=features).sort_values(ascending=False)
print("Importancia de las variables (¿qué define a un buen docente?):")
print(importancias, "\n")

# =========================================================
# 4. PREDECIR EL ÉXITO DE LOS NUEVOS CANDIDATOS
# =========================================================
# Preparamos los datos de los nuevos candidatos
X_nuevos = df_nuevos[features]

# Hacemos la predicción (0 = No será buen docente, 1 = Sí será buen docente)
predicciones_nuevos = modelo.predict(X_nuevos)

# También extraemos la probabilidad de éxito (ej. 80% seguro de que será bueno)
probabilidades = modelo.predict_proba(X_nuevos)[:, 1] # Tomamos la columna de la clase "1"

# Agregamos los resultados al DataFrame original
df_nuevos['Prediccion_Exito_6_Meses'] = predicciones_nuevos
df_nuevos['Etiqueta_Sugerida'] = df_nuevos['Prediccion_Exito_6_Meses'].apply(lambda x: 'CONTRATAR' if x == 1 else 'RECHAZAR')
df_nuevos['Probabilidad_de_Exito'] = (probabilidades * 100).round(1).astype(str) + '%'

# =========================================================
# 5. GUARDAR LOS RESULTADOS EN UN NUEVO EXCEL
# =========================================================
archivo_salida = 'resultado_prediccion_nuevos_docentes.xlsx'

# Guardamos solo las columnas más importantes para Recursos Humanos
columnas_finales = [
    'ID_Docente', 'Nombre', 'Prediccion_Exito_6_Meses', 
    'Etiqueta_Sugerida', 'Probabilidad_de_Exito',
    'Puntaje_Clase_Muestra', 'Puntaje_Empatia'
]
df_final = df_nuevos[columnas_finales]

# Exportar a Excel sin el índice
df_final.to_excel(archivo_salida, index=False)

print(f"¡Proceso finalizado! Los resultados se han guardado en: '{archivo_salida}'")