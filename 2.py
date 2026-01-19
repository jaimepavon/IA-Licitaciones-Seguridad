import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# 1. Carga del dataset generado por el script de extracción
# Simulamos el CSV que creamos en el paso anterior
try:
    df = pd.read_csv('dataset_licitaciones_seguridad.csv')
except FileNotFoundError:
    # Creamos datos de ejemplo para que puedas probar el código inmediatamente
    data = {
        'presupuesto_base': [150000, 500000, 20000, 1200000, 300000],
        'num_vigilantes': [2, 10, 1, 25, 5],
        'horas_totales': [3000, 18000, 1500, 45000, 9000],
        'solvencia_tecnica_eur': [50000, 200000, 10000, 1000000, 150000],
        'ubicacion_codigo': [1, 2, 3, 1, 4], # 1:Madrid, 2:BCN, 3:Resto, 4:Islas
        'tipo_seguridad': ['Vigilancia', 'Sistemas', 'Vigilancia', 'Vigilancia', 'Sistemas'],
        'ganada_historico': [1, 0, 1, 0, 1] # 1=Viable, 0=No viable
    }
    df = pd.DataFrame(data)

# --- PASO A: NORMALIZACIÓN (Igual que el /255 de MNIST) ---
# En MNIST dividíamos por 255 porque era el máximo. Aquí usamos MinMaxScaler 
# para que todos los valores (presupuestos millonarios vs nº de vigilantes) 
# estén en el rango [0, 1]. Esto evita que el presupuesto "ahogue" a las demás variables.

scaler = MinMaxScaler()
cols_numericas = ['presupuesto_base', 'num_vigilantes', 'horas_totales', 'solvencia_tecnica_eur']
df[cols_numericas] = scaler.fit_transform(df[cols_numericas])

# --- PASO B: ONE-HOT ENCODING (Categorías a Vectores) ---
# Al igual que MNIST convierte etiquetas 0-9 en vectores, convertimos 
# 'tipo_seguridad' y 'ubicacion_codigo' en columnas binarias.
df = pd.get_dummies(df, columns=['tipo_seguridad', 'ubicacion_codigo'])

# --- PASO C: CREACIÓN DE ETIQUETAS (y_train) ---
# Definimos nuestra variable objetivo
y = df['ganada_historico'].values
X = df.drop(columns=['ganada_historico']).values

# --- PASO D: PREPARACIÓN DE TENSORES ---
# Dividimos en entrenamiento y prueba (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convertir a float32 (formato estándar de Keras/TensorFlow)
X_train = X_train.astype('float32')
y_train = y_train.astype('float32')

print(f"✅ Tensores listos:")
print(f"Shape de X_train (Entradas): {X_train.shape}") # Ejemplo: (Num_Licitaciones, Num_Variables)
print(f"Shape de y_train (Salidas): {y_train.shape}")
print("\nEjemplo de la primera fila normalizada:\n", X_train[0])