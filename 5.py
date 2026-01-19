import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

def evaluar_nueva_licitacion(datos_brutos, modelo, scaler, columnas_entrenamiento):
    """
    datos_brutos: Diccionario con presupuesto, vigilantes, horas, etc.
    modelo: La red neuronal entrenada.
    scaler: El objeto MinMaxScaler guardado del entrenamiento.
    columnas_entrenamiento: La lista de columnas tras el One-Hot Encoding.
    """
    # 1. Convertir a DataFrame y aplicar One-Hot Encoding
    df_nuevo = pd.DataFrame([datos_brutos])
    df_nuevo = pd.get_dummies(df_nuevo)
    
    # 2. Reindexar para asegurar que tiene las mismas columnas que el modelo vio al entrenar
    # (Si falta una categoría de ubicación, se rellena con 0)
    df_nuevo = df_nuevo.reindex(columns=columnas_entrenamiento, fill_value=0)
    
    # 3. Normalizar valores numéricos (Presupuesto, Horas...)
    cols_norm = ['presupuesto_base', 'num_vigilantes', 'horas_totales', 'solvencia_tecnica_eur']
    df_nuevo[cols_norm] = scaler.transform(df_nuevo[cols_norm])
    
    # 4. Predicción
    probabilidad = modelo.predict(df_nuevo)[0][0]
    
    print(f"--- ANÁLISIS DE VIABILIDAD ---")
    print(f"Probabilidad de éxito: {probabilidad:.2%}")
    if probabilidad > 0.7:
        print("Resultado: ALTAMENTE VIABLE. Preparar oferta.")
    elif probabilidad > 0.4:
        print("Resultado: RIESGO MODERADO. Revisar márgenes.")
    else:
        print("Resultado: NO VIABLE. Descartar para evitar costes fijos.")
    
    return probabilidad

# Ejemplo de uso:
nueva_lic = {
    'presupuesto_base': 450000, 
    'num_vigilantes': 8, 
    'horas_totales': 14000, 
    'solvencia_tecnica_eur': 200000,
    'tipo_seguridad_Vigilancia': 1,
    'ubicacion_codigo_1': 1 # Madrid
}
# evaluar_nueva_licitacion(nueva_lic, modelo_seguridad, scaler, df.columns.drop('ganada_historico'))

def mostrar_analisis_errores(X_test, y_test, modelo):
    # Obtener predicciones (0 o 1)
    y_pred_prob = modelo.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # Crear matriz
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicho: NO', 'Predicho: SÍ'],
                yticklabels=['Real: NO', 'Real: SÍ'])
    plt.xlabel('Predicción del Modelo')
    plt.ylabel('Realidad (Histórico)')
    plt.title('Matriz de Confusión: Viabilidad de Licitaciones')
    plt.show()
    
    # Extracción de Falsos Positivos
    falsos_positivos = cm[0][1]
    print(f"\n⚠️ ALERTA DE COSTES:")
    print(f"El modelo ha cometido {falsos_positivos} FALSOS POSITIVOS.")
    print(f"Esto significa que en {falsos_positivos} ocasiones te recomendó ir a una licitación que ibas a perder.")
    print(f"Si preparar cada oferta cuesta 2.000€, has tenido un riesgo de pérdida de {falsos_positivos * 2000}€.")