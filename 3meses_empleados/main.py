import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

# 1. Cargar el archivo de Excel de prueba
print("Cargando base de datos...")
df = pd.read_excel('datos_empleados_prueba.xlsx')

# 2. Separar las características previas a la contratación (X) de las calificaciones futuras (y)
columnas_entrada = ['Edad', 'Experiencia_Anos', 'Nivel_Estudios', 'Puesto_Postulado', 'Puntaje_Psicometrico', 'Examen_Tecnico']
columnas_salida = ['Calificacion_Mes_1', 'Calificacion_Mes_2', 'Calificacion_Mes_3']

X = df[columnas_entrada]
y = df[columnas_salida]

# 3. Preprocesamiento: La red neuronal necesita que todo sea numérico y esté a la misma escala
preprocesador = ColumnTransformer(
    transformers=[
        ('numeros', StandardScaler(), ['Edad', 'Experiencia_Anos', 'Puntaje_Psicometrico', 'Examen_Tecnico']),
        ('categorias', OneHotEncoder(handle_unknown='ignore'), ['Nivel_Estudios', 'Puesto_Postulado'])
    ])

# 4. Construir la Arquitectura de la Red Neuronal (Multisalida nativa)
red_neuronal = MLPRegressor(
    hidden_layer_sizes=(64, 32), # Dos capas ocultas: la primera con 64 neuronas, la segunda con 32
    activation='relu',           # Función de activación estándar para este tipo de datos
    solver='adam',               # Optimizador eficiente
    max_iter=1500,               # Épocas máximas para asegurar que el modelo converja
    random_state=42              # Semilla para que los resultados sean reproducibles
)

# 5. Crear un Pipeline (Encadena la transformación de datos y la red neuronal)
modelo = Pipeline(steps=[
    ('preprocesador', preprocesador),
    ('red_neuronal', red_neuronal)
])

# 6. Entrenar el modelo con el historial de empleados
print("Entrenando la red neuronal...")
modelo.fit(X, y)

# 7. Realizar predicciones
# Nota: Aquí le estamos pasando los mismos datos a modo de prueba. 
# En un escenario real, X sería la lista de los *nuevos* candidatos postulados.
predicciones = modelo.predict(X)

# 8. Unir las predicciones al registro y exportar un nuevo archivo
df_resultados = df.copy()
df_resultados['Proyeccion_Mes_1'] = np.round(predicciones[:, 0], 1)
df_resultados['Proyeccion_Mes_2'] = np.round(predicciones[:, 1], 1)
df_resultados['Proyeccion_Mes_3'] = np.round(predicciones[:, 2], 1)

# Guardar las proyecciones en un nuevo Excel
archivo_salida = 'proyeccion_nuevos_candidatos.xlsx'
df_resultados.to_excel(archivo_salida, index=False)

print(f"\n¡Proceso completado! Se ha generado el archivo: {archivo_salida}")
print("\nVista previa de las calificaciones calculadas por la Red Neuronal:")
print(df_resultados[['Nombre', 'Proyeccion_Mes_1', 'Proyeccion_Mes_2', 'Proyeccion_Mes_3']].head())