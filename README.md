# 🧠 Machine Learning Regression with TensorFlow

Este proyecto implementa un pipeline completo de Machine Learning utilizando **Python, TensorFlow, Keras y scikit-learn**.  
El objetivo es entrenar un modelo de regresión para predecir los valores medios de viviendas utilizando el **California Housing Dataset**.

---
```bash
# 🚀 Tecnologías utilizadas

- Python 3.11  
- TensorFlow / Keras  
- Pandas  
- NumPy  
- Scikit-Learn  
- Matplotlib  

---

# 📂 Estructura del proyecto

ml-tensorflow-regression/
│
├── data/
│ └── housing.csv
│
├── src/
│ ├── preprocess.py # Limpieza y escalado de datos
│ ├── model.py # Definición del modelo TensorFlow
│ └── train.py # Entrenamiento, evaluación y guardado
│
├── trained_model.h5 # Modelo entrenado
├── scaler.pkl # Scaler de datos
├── training_history.png # Gráfica del entrenamiento
├── requirements.txt
└── README.md

---

# 📊 Resultados del entrenamiento

El modelo logra valores estables de:

- **Loss (MSE)**: baja progresivamente  
- **MAE**: error absoluto competitivo para este dataset  

Gráfica generada durante el entrenamiento:

---

# 🧪 Cómo entrenar el modelo

1. Instalar dependencias:

pip install -r requirements.txt

Ejecutar entrenamiento:

python src/train.py

Esto generará:

trained_model.h5

scaler.pkl

training_history.png

---

#🔮 Cómo usar el modelo entrenado

import tensorflow as tf
import joblib
import numpy as np

# Cargar modelo entrenado y scaler
model = tf.keras.models.load_model("trained_model.h5")
scaler = joblib.load("scaler.pkl")

# Ejemplo de entrada (8 características)
sample = np.array([[8.3252, 41., 6.9841, 1.0238, 322., 2.5556, 37.88, -122.23]])

# Escalar con el mismo scaler utilizado durante el entrenamiento
sample_scaled = scaler.transform(sample)

# Hacer predicción
prediction = model.predict(sample_scaled)
print("Predicción:", prediction[0][0])


---

# 📘 Objetivo del proyecto

Este repositorio demuestra habilidades profesionales en:

- Limpieza y preprocesamiento de datos  
- Construcción de modelos con TensorFlow/Keras  
- Entrenamiento y evaluación de modelos  
- Generación de gráficas de desempeño  
- Organización de proyectos de Machine Learning  
- Uso de pipelines reproducibles  

Perfecto para demostrar dominio práctico en entrevistas.

---

# 👤 Autor

**Jenrry Claudio Del Sol Tamayo**  
Desarrollador Python & Machine Learning  
GitHub: https://github.com/JenrryC

---

# 📜 Licencia

Este proyecto es de uso libre con fines educativos, profesionales y demostrativos.
