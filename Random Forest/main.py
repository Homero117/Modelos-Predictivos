import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def recomendar_vacaciones(archivo_entrada, archivo_salida, presupuesto, dias_libres, clima_minimo):
    
    print(f"\nAbriendo la base de datos: '{archivo_entrada}'...")
    
    # 1. LEER EL EXCEL DE ENTRADA (Usando las pestañas específicas)
    try:
        df_opciones = pd.read_excel(archivo_entrada, sheet_name='Catalogo_Destinos')
        df_historial = pd.read_excel(archivo_entrada, sheet_name='Historial_Gustos')
    except Exception as e:
        print(f"❌ Error al leer el archivo Excel. Asegúrate de que exista y tenga las pestañas correctas. Detalle: {e}")
        return
    
    # 2. FILTRO DURO (Presupuesto y Tiempo)
    df_filtrado = df_opciones[
        (df_opciones['Costo_USD'] <= presupuesto) & 
        (df_opciones['Dias_Minimos'] <= dias_libres)
    ].copy()
    
    # 3. FILTRO DE CLIMA
    df_filtrado = df_filtrado[df_filtrado['Clima_Score'] >= clima_minimo].copy()
    
    if df_filtrado.empty:
        print("❌ Ningún destino cumple con tu presupuesto, tiempo y clima en este momento.")
        return
        
    print(f"✅ Destinos que pasaron los filtros duros: {len(df_filtrado)}")
    
    # 4. EL BOSQUE DE GUSTOS (Random Forest)
    print("Entrenando el Random Forest con tu historial de gustos...")
    X_train = df_historial[['Aventura', 'Playa', 'Cultura']]
    y_train = df_historial['Le_Gusto']
    
    modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo_rf.fit(X_train, y_train)
    
    # 5. PREDECIR EL "MATCH" DE LOS DESTINOS FILTRADOS
    X_pred = df_filtrado[['Aventura', 'Playa', 'Cultura']]
    
    # Extraemos la probabilidad de que "Sí le guste" (Columna 1)
    probabilidades = modelo_rf.predict_proba(X_pred)[:, 1]
    df_filtrado['Match_Gustos_%'] = (probabilidades * 100).round(2)
    
    # 6. ORDENAR Y EXPORTAR A UN NUEVO EXCEL
    df_final = df_filtrado.sort_values(by='Match_Gustos_%', ascending=False)
    
    # Guardamos solo las columnas más relevantes para la salida
    columnas_salida = ['Destino', 'Costo_USD', 'Dias_Minimos', 'Clima_Score', 'Match_Gustos_%']
    df_final[columnas_salida].to_excel(archivo_salida, index=False)
    
    print(f"🎉 ¡Listo! Resultados guardados exitosamente en: '{archivo_salida}'")
    print("\n--- TUS MEJORES OPCIONES ---")
    print(df_final[['Destino', 'Costo_USD', 'Match_Gustos_%']].to_string(index=False))

# =====================================================================
# EJECUCIÓN DEL PROGRAMA
# =====================================================================
# Parámetros del usuario para el viaje actual:
MI_PRESUPUESTO = 1600      
MIS_DIAS = 10              
CLIMA_ACEPTABLE = 6        

recomendar_vacaciones(
    archivo_entrada='plantilla_vacaciones.xlsx', # El archivo Excel que creamos
    archivo_salida='mis_resultados_vacaciones.xlsx', # El Excel nuevo que se generará
    presupuesto=MI_PRESUPUESTO,
    dias_libres=MIS_DIAS,
    clima_minimo=CLIMA_ACEPTABLE
)