import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. Cargar las bases de datos desde el Excel de prueba
archivo_excel = 'datos_riesgo_credito.xlsx'
df_train = pd.read_excel(archivo_excel, sheet_name='Historial_Entrenamiento')
df_new = pd.read_excel(archivo_excel, sheet_name='Nuevos_Clientes')

# 2. Ingeniería de Características (Preprocesamiento)
# Calculamos el Ratio Deuda-Ingreso (DTI)
df_train['DTI'] = df_train['Deuda_Actual'] / df_train['Ingresos_Mensuales']
# Aplicamos la transformación logarítmica a los valores monetarios
df_train['Log_Ingresos'] = np.log(df_train['Ingresos_Mensuales'])
df_train['Log_Monto'] = np.log(df_train['Monto_Prestado'])

# Definimos variables independientes (X) y la dependiente/target (y)
X_train = df_train[['Score_Crediticio', 'Log_Ingresos', 'DTI', 'Log_Monto']]
y_train = df_train['Impago']

# 3. Entrenar el Modelo Híbrido
modelo = LogisticRegression(solver='lbfgs')
modelo.fit(X_train, y_train)

# Extraemos los coeficientes matemáticos aprendidos (los valores Beta)
beta_0 = modelo.intercept_[0]
beta_score = modelo.coef_[0][0]
beta_ingresos = modelo.coef_[0][1]
beta_dti = modelo.coef_[0][2]
beta_monto = modelo.coef_[0][3]

print("Modelo entrenado exitosamente.")

# 4. Motor de Decisión: Calcular Topes para Nuevos Clientes
# Establecemos el nivel de riesgo máximo aceptable del banco (ej. 5%)
R_max = 0.05
# Calculamos el logit o "z_max" aceptable
z_max = np.log(R_max / (1 - R_max))

def calcular_tope(row):
    score = row['Score_Crediticio']
    ingresos = row['Ingresos_Mensuales']
    deuda = row['Deuda_Actual']
    
    # Evitar divisiones por cero si no hay ingresos reportados
    if ingresos <= 0: return 0 
    
    dti = deuda / ingresos
    log_ingresos = np.log(ingresos)
    
    # Despejamos "Log_Monto" de la ecuación de regresión logística
    # z = B0 + B1(Score) + B2(Log_Ing) + B3(DTI) + B4(Log_Monto)
    try:
        log_limite = (z_max - beta_0 - (beta_score * score) - (beta_ingresos * log_ingresos) - (beta_dti * dti)) / beta_monto
        
        # Aplicamos la función exponencial para devolver el logaritmo a la moneda real
        limite_final = np.exp(log_limite)
        return round(limite_final, 2)
    except:
        # En caso de datos anómalos o división por cero
        return 0

# Aplicamos la lógica a cada fila de clientes nuevos
df_new['Tope_Asignado'] = df_new.apply(calcular_tope, axis=1)

# 5. Exportar Resultados
archivo_salida = 'clientes_evaluados.xlsx'
df_new.to_excel(archivo_salida, index=False)
print(f"Topes calculados y exportados a: {archivo_salida}")

# Mostrar una vista previa en consola
print("\n--- Vista Previa de Aprobaciones ---")
print(df_new[['Nombre', 'Score_Crediticio', 'Tope_Asignado']].head())