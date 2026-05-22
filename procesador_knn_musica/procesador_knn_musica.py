import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def procesar_musica_knn(archivo_base_datos, archivo_nuevas_canciones, archivo_salida):
    print("Cargando archivos de Excel...")
    df_train = pd.read_excel(archivo_base_datos)
    df_test = pd.read_excel(archivo_nuevas_canciones)
    
    # Columnas de características numéricas
    features = ['Bailabilidad', 'Energia', 'Tempo', 'Valencia']
    
    print("Preprocesando y escalando características...")
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(df_train[features])
    X_test_scaled = scaler.transform(df_test[features])
    y_train = df_train['Genero']
    
    print("Entrenando Modelo de Clasificación (Género)...")
    knn_clf = KNeighborsClassifier(n_neighbors=3)
    knn_clf.fit(X_train_scaled, y_train)
    preds_genero = knn_clf.predict(X_test_scaled)
    
    print("Entrenando Modelo de Recomendación (Similitud Coseno)...")
    knn_rec = NearestNeighbors(n_neighbors=3, metric='cosine')
    knn_rec.fit(X_train_scaled)
    distances, indices = knn_rec.kneighbors(X_test_scaled)
    
    recomendaciones = []
    for idx_list in indices:
        rec_songs = df_train.iloc[idx_list]['Titulo'].tolist()
        recomendaciones.append(", ".join(rec_songs))
        
    # Asignar resultados
    df_result = df_test.copy()
    df_result['Genero_Predicho'] = preds_genero
    df_result['Canciones_Recomendadas'] = recomendaciones
    
    # Guardar temporalmente a Excel
    df_result.to_excel(archivo_salida, index=False)
    
    print("Dando formato estético profesional al archivo de salida...")
    wb = openpyxl.load_workbook(archivo_salida)
    ws = wb.active
    ws.title = "Resultados KNN"
    
    # Paleta de colores profesional (Gris Azulado / pizarra)
    header_fill = PatternFill(start_color="34495E", end_color="34495E", fill_type="solid")
    zebra_fill = PatternFill(start_color="F2F4F4", end_color="F2F4F4", fill_type="solid")
    highlight_fill = PatternFill(start_color="E8F8F5", end_color="E8F8F5", fill_type="solid")
    
    font_header = Font(name="Arial", size=11, bold=True, color="FFFFFF")
    font_body = Font(name="Arial", size=10, color="000000")
    font_bold = Font(name="Arial", size=10, bold=True, color="111111")
    
    thin_border = Border(
        left=Side(style='thin', color='BDC3C7'), right=Side(style='thin', color='BDC3C7'),
        top=Side(style='thin', color='BDC3C7'), bottom=Side(style='thin', color='BDC3C7')
    )
    
    # Formatear cabeceras
    for col_num in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_num)
        cell.fill = header_fill
        cell.font = font_header
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws.row_dimensions[1].height = 28
    
    # Formatear filas de datos
    for row_num in range(2, ws.max_row + 1):
        is_even = (row_num % 2 == 0)
        for col_num in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_num, column=col_num)
            cell.font = font_body
            cell.border = thin_border
            
            header_name = ws.cell(row=1, column=col_num).value
            if header_name in features:
                cell.alignment = Alignment(horizontal="right", vertical="center")
                cell.number_format = '0.00' if header_name != 'Tempo' else '#,##0'
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
                
            if header_name in ['Genero_Predicho', 'Canciones_Recomendadas']:
                cell.fill = highlight_fill
                cell.font = font_bold
            elif is_even:
                cell.fill = zebra_fill
        ws.row_dimensions[row_num].height = 22
        
    # Autoajuste de columnas
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
        
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    wb.save(archivo_salida)
    print(f"¡Proceso completado con éxito! Archivo guardado como: {archivo_salida}")

if __name__ == '__main__':
    # Nombres de archivos de ejemplo
    procesar_musica_knn('base_mitica_musical.xlsx', 'canciones_nuevas.xlsx', 'resultado_predicciones_musica.xlsx')
