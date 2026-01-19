import tensorflow as tf
from tensorflow.keras import layers, models

def crear_modelo_licitaciones(input_dim):
    """
    input_dim: Número de variables de entrada (después del One-Hot Encoding).
    """
    model = models.Sequential([
        # CAPA DE ENTRADA
        # El tamaño coincide con las variables extraídas (ej. presupuesto, horas, etc.)
        layers.Input(shape=(input_dim,)),
        
        # 1ª CAPA OCULTA: Captura relaciones básicas entre variables
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2), # Técnica para evitar sobreajuste
        
        # 2ª CAPA OCULTA: Aprende combinaciones más complejas (ej. ratio presupuesto/horas)
        layers.Dense(32, activation='relu'),
        
        # 3ª CAPA OCULTA: Refina la lógica antes de la decisión final
        layers.Dense(16, activation='relu'),
        
        # CAPA DE SALIDA
        # Una sola neurona con Sigmoide para darnos una probabilidad entre 0 y 1
        # (0 = No viable / 1 = Muy viable)
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model

# Supongamos que tras el preprocesamiento tenemos 12 columnas (características)
input_shape = 12 
modelo_seguridad = crear_modelo_licitaciones(input_shape)

# Resumen del modelo
modelo_seguridad.summary()