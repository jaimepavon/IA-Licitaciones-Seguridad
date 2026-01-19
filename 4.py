from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import Precision

# 1. CONFIGURACIÓN DEL MODELO (Compilación)
# Usamos 'binary_crossentropy' porque nuestra salida es una probabilidad (0 a 1)
model.compile(
    optimizer='adam', 
    loss='binary_crossentropy', 
    metrics=['accuracy', Precision(name='precision')]
)

# 2. CONFIGURACIÓN DEL EARLY STOPPING (Evitar Sobreajuste)
# Esta herramienta detendrá el entrenamiento automáticamente si la red deja de mejorar
early_stop = EarlyStopping(
    monitor='val_loss',      # Vigila la pérdida en los datos que la red no conoce
    patience=10,             # Si en 10 épocas no mejora, se detiene
    restore_best_weights=True # Se queda con la "mejor versión" de la red, no con la última
)

# 3. ENTRENAMIENTO (El "estudio" de la red)
history = model.fit(
    X_train, 
    y_train,
    epochs=100,              # Ponemos muchas, pero el EarlyStopping decidirá cuándo parar
    batch_size=32,           # Grupos de 32 licitaciones para ajustar pesos
    validation_split=0.2,    # RESERVA DEL 20% (Tal como pide tu teoría del Bloque 5)
    callbacks=[early_stop],   # Activamos el freno de mano contra el overfitting
    verbose=1
)