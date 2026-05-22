import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

def generar_recomendaciones():
    # 1. Cargar los datos desde el Excel de prueba
    ruta_excel = "historial_restaurante.xlsx"
    print(f"Cargando historial de {ruta_excel}...")
    
    # Leer el historial de ventas (entrenamiento) y las nuevas consultas (predicción)
    df_historial = pd.read_excel(ruta_excel, sheet_name="Historial_Ventas")
    df_nuevas = pd.read_excel(ruta_excel, sheet_name="Nuevas_Combinaciones")
    
    # 2. Definir las variables que el árbol usará para aprender (Features)
    features = ["Platillo_Principal", "Horario", "Clima", "Dia_Semana"]
    variable_objetivo = "Acompanamiento_Ideal"
    
    # 3. Transformación de Datos Simbólicos a Numéricos (Label Encoding)
    # Los árboles en sklearn necesitan números, por lo que traducimos el texto temporalmente
    encoders = {}
    X_entrenamiento = pd.DataFrame()
    X_prediccion = pd.DataFrame()
    
    for col in features:
        le = LabelEncoder()
        # Entrenamos el codificador con todos los valores posibles de ambas hojas
        valores_posibles = list(df_historial[col].unique()) + list(df_nuevas[col].unique())
        le.fit(valores_posibles)
        
        encoders[col] = le
        X_entrenamiento[col] = le.transform(df_historial[col])
        X_prediccion[col] = le.transform(df_nuevas[col])
    
    y_entrenamiento = df_historial[variable_objetivo]
    
    # 4. Creación y Entrenamiento del Árbol de Decisión Simbólico
    # Utilizamos el criterio de "entropía" para maximizar la ganancia de información
    arbol = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=5)
    arbol.fit(X_entrenamiento, y_entrenamiento)
    
    # 5. Generar la Predicción para las nuevas combinaciones
    print("Analizando combinaciones y generando recomendaciones óptimas...")
    predicciones = arbol.predict(X_prediccion)
    
    # Agregar la respuesta al dataframe original
    df_nuevas["Recomendacion_Optima"] = predicciones
    
    # 6. Exportar los resultados a un nuevo archivo Excel
    archivo_salida = "recomendaciones_generadas_local.xlsx"
    df_nuevas.to_excel(archivo_salida, index=False, sheet_name="Recomendaciones")
    print(f"¡Éxito! Las recomendaciones han sido guardadas en: {archivo_salida}")

if __name__ == "__main__":
    generar_recomendaciones()