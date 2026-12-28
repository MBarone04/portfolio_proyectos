# Análisis Exploratorio y Predicción de Supervivencia en el Titanic

Este proyecto realiza un análisis estadístico y visual sobre **Titanic-Dataset.csv** para identificar los factores demográficos y socioeconómicos que influyeron en la supervivencia de los pasajeros, seguido de la construcción y comparación de modelos de Machine Learning para predecir la supervivencia.

## 📂 Estructura del Proyecto
```text
├── data/               # Dataset original (Titanic-Dataset.csv)
├── notebooks/          # Jupyter Notebook con el análisis completo y gráficos
├── images/             # Gráficos exportados del análisis exploratorio
└── README.md           # Documentación del proyecto
```

## Objetivos
* Limpiar y transformar datos faltantes y crear variables derivadas del dataset original
* Analizar la composición demográfica del barco por clase, sexo y grupo etario.
* Evaluar el impacto de variables clave (clase socioeconómica, precio del boleto, compañía familiar) en la tasa de supervivencia.
* Entrenar y comparar distintos algoritmos de clasificación para seleccionar el más efectivo.

## Hallazgos
* **Distribución por clase y tarifas:** La tercera clase concentraba más del doble de pasajeros que la primera o segunda, mientras que el boleto promedio de primera clase superaba la suma de los boletos de las otras dos clases juntas.
* **Sexo y edad:** Las mujeres y los niños presentaron tasas de supervivencia significativamente mayores respecto a los hombres adultos.

![Supervivencia por Sexo](images/supervivencia_sexo.png)

* **Acompañamiento:** Viajar acompañado frente a viajar solo mostró diferencias claras en las probabilidades de supervivencia según el tamaño del grupo familiar.

![Supervivencia por Acompañamiento](images/supervivencia_acompanado.png)

## Modelado Predictivo y Resultados

Se evaluaron **5 algoritmos de clasificación** utilizando validación cruzada estratificada (se mantiene la misma proporción de clases en cada partición de entrenamiento y validación que en el dataset original).

**Conclusión del modelado:** **Gradient Boosting** obtuvo el mejor rendimiento global (**83.39% de exactitud** y **0.7678 de F1-Score**), logrando el mejor equilibrio entre detectar sobrevivientes reales (*Recall*) y evitar falsos positivos (*Precision*).


| Modelo | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **83.39%** | **82.74%** | **71.92%** | **0.7678** |
| Random Forest | 82.60% | 84.88% | 66.66% | 0.7460 |
| Árbol de Decisión | 82.38% | 85.72% | 65.17% | 0.7376 |
| KNN (Vecinos Cercanos) | 81.03% | 78.08% | 70.47% | 0.7396 |
| Regresión Logística | 80.92% | 77.01% | 71.91% | 0.7425 |
