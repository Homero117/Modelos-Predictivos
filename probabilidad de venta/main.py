import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def predecir_probabilidad_ventas(archivo_entrada, archivo_salida):
    print(f"Cargando datos desde: {archivo_entrada}...")
    
    # 1. Leer el archivo Excel
    # Usamos openpyxl como motor por defecto para archivos .xlsx
    df = pd.read_excel(archivo_entrada, engine='openpyxl')
    
    # 2. Definir las variables
    # Reemplaza estos nombres con las columnas reales de tu Excel que indican correlación
    # Por ejemplo: 'visitas_web', 'apertura_emails', 'presupuesto_estimado'
    columnas_predictoras = ['Score_Interaccion', 'Llamadas_Contestadas', 'Dias_Desde_Contacto']
    
    # La columna que nos dice si históricamente se cerró la venta (1 = Sí, 0 = No)
    columna_objetivo = 'Venta_Cerrada'
    
    X = df[columnas_predictoras]
    y = df[columna_objetivo]
    
    # 3. Escalar los datos (Recomendado para Regresión Logística)
    # Esto equilibra las variables para que una no domine a las otras solo por tener números más grandes
    scaler = StandardScaler()
    X_escalado = scaler.fit_transform(X)
    
    # 4. Crear y Entrenar el Modelo
    print("Entrenando el modelo de Regresión Logística...")
    modelo = LogisticRegression(random_state=42)
    modelo.fit(X_escalado, y)
    
    # 5. Predecir Probabilidades
    # predict_proba devuelve dos columnas: probabilidad de 0 (no venta) y de 1 (venta).
    # Tomamos la columna [:, 1] que representa la probabilidad de Venta (1)
    probabilidades = modelo.predict_proba(X_escalado)[:, 1]
    
    # 6. Añadir los resultados al DataFrame original
    # Multiplicamos por 100 y redondeamos para verlo como un porcentaje más legible
    df['Probabilidad_de_Venta (%)'] = (probabilidades * 100).round(2)
    
    # 7. Generar el nuevo archivo Excel con los resultados
    print(f"Guardando resultados en: {archivo_salida}...")
    df.to_excel(archivo_salida, index=False, engine='openpyxl')
    print("¡Proceso terminado con éxito!")

# --- Ejecución del programa ---
if __name__ == "__main__":
    # Nombre de tu archivo original y cómo quieres que se llame el nuevo
    EXCEL_ORIGINAL = "datos_clientes.xlsx"
    EXCEL_RESULTADOS = "resultados_predicciones.xlsx"
    
    # Llamamos a la función
    predecir_probabilidad_ventas(EXCEL_ORIGINAL, EXCEL_RESULTADOS)