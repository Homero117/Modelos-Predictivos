import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# =======================================================
# PARTE 1: CARGAR DATOS DESDE UN ARCHIVO EXISTENTE
# =======================================================
# El programa asume que el archivo se llama 'datos_estudiantes_prueba.xlsx' 
# y que está guardado exactamente en la misma carpeta que este script de Python.
nombre_archivo_entrada = 'datos_estudiantes_prueba.xlsx'

try:
    df_datos = pd.read_excel(nombre_archivo_entrada)
    print(f"Archivo '{nombre_archivo_entrada}' cargado exitosamente con {len(df_datos)} registros.")
except FileNotFoundError:
    print(f"Error: No se encontró el archivo '{nombre_archivo_entrada}' en la carpeta actual.")
    exit()

# =======================================================
# PARTE 2: PREPARACIÓN Y ENTRENAMIENTO DEL MODELO SVM
# =======================================================
# Seleccionamos las columnas de entrada (X) y la columna objetivo (y)
# NOTA: Si tu Excel tiene nombres de columnas diferentes, debes cambiarlos aquí.
columnas_caracteristicas = ['Asistencia_Pct', 'Promedio', 'Ayuda_Financiera', 'Horas_Trabajo_Semana']
columna_objetivo = 'Abandono_Historico'

X = df_datos[columnas_caracteristicas]
y = df_datos[columna_objetivo]

# Escalar los datos para que la Máquina de Vectores de Soporte funcione correctamente
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Crear y entrenar el modelo SVM (con probability=True para obtener porcentajes)
svm_model = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
svm_model.fit(X_scaled, y)

# =======================================================
# PARTE 3: PREDICCIÓN Y EXPORTACIÓN
# =======================================================
# Calcular la probabilidad de abandono para cada estudiante
probabilidades_abandono = svm_model.predict_proba(X_scaled)[:, 1]

# Crear un nuevo DataFrame copiando el original y añadiendo los resultados
df_resultados = df_datos.copy()
df_resultados['Probabilidad_Abandono_Pct'] = np.round(probabilidades_abandono * 100, 2)

# Clasificar el nivel de riesgo
df_resultados['Nivel_Riesgo'] = np.where(df_resultados['Probabilidad_Abandono_Pct'] > 70, 'Alto',
                                 np.where(df_resultados['Probabilidad_Abandono_Pct'] > 40, 'Medio', 'Bajo'))

# Exportar el resultado a un nuevo archivo en la misma carpeta
nombre_archivo_salida = 'predicciones_abandono_resultados.xlsx'
df_resultados.to_excel(nombre_archivo_salida, index=False)

print(f"Proceso completado. Resultados guardados en: '{nombre_archivo_salida}'")