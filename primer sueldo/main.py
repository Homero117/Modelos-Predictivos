import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB

# =========================================================
# 1. CARGAR LOS ARCHIVOS EXCEL EXTERNOS
# =========================================================
# El programa buscará los archivos en la misma carpeta donde se ejecuta
try:
    print("Leyendo archivos de Excel...")
    df_train = pd.read_excel('historial_empleados.xlsx')
    df_new = pd.read_excel('nuevos_candidatos.xlsx')
    print("✅ Archivos cargados correctamente.\n")
except FileNotFoundError as e:
    print(f"❌ ERROR: No se encontró el archivo {e.filename}. Asegúrate de haberlo creado.")
    exit()

# =========================================================
# 2. PREPARACIÓN DE LOS DATOS
# =========================================================
# Definimos las columnas que el modelo usará para aprender y predecir
features = ['Ingles', 'Certificaciones', 'Stack', 'Experiencia']
target = 'Rango_Sueldo'

# Inicializamos el codificador para convertir tus textos a números.
# 'handle_unknown' evita que el programa falle si en tus nuevos candidatos 
# pones una habilidad que no existía en el historial original.
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

# Entrenamos el codificador y transformamos los datos del historial
X_train = encoder.fit_transform(df_train[features])
y_train = df_train[target]

# =========================================================
# 3. ENTRENAMIENTO Y PREDICCIÓN CON NAIVE BAYES
# =========================================================
# Inicializamos y entrenamos el modelo
nb_model = CategoricalNB()
nb_model.fit(X_train, y_train)

# Transformamos los datos de los nuevos candidatos
X_new = encoder.transform(df_new[features])

# Generamos las predicciones
predicciones = nb_model.predict(X_new)

# =========================================================
# 4. EXPORTAR RESULTADOS
# =========================================================
# Añadimos la columna de resultados a tu DataFrame de nuevos candidatos
df_new['Rango_Sueldo_Predicho'] = predicciones

# Guardamos el resultado final en un nuevo Excel
archivo_salida = 'predicciones_candidatos.xlsx'
df_new.to_excel(archivo_salida, index=False)

print("=== RESULTADOS DE LA PREDICCIÓN ===")
print(df_new[['Candidato', 'Rango_Sueldo_Predicho']])
print(f"\n✅ Proceso terminado. Puedes abrir el archivo '{archivo_salida}'.")