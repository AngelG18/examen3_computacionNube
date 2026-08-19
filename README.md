# examen3_computacionNube
# Clasificador de Imágenes con IA

Proyecto desarrollado para el examen práctico de **Computación en la Nube** de la **Universidad Tecnológica de Honduras (UTH)**.
La aplicación utiliza un modelo básico de **Machine Learning** entrenado con el dataset **CIFAR-10** para identificar objetos presentes en imágenes subidas por el usuario o capturadas mediante la cámara.

## Objetivo
Desarrollar e implementar en la nube un modelo básico de clasificación de imágenes que permita identificar diferentes tipos de objetos y mostrar el nivel de confianza de la predicción.

## Tecnologías utilizadas
* Python
* Google Colab
* TensorFlow / Keras
* Streamlit
* GitHub
* Streamlit Community Cloud
* NumPy
* Pillow

## Dataset
Se utilizó el dataset **CIFAR-10**, incluido directamente en TensorFlow/Keras.

## Entrenamiento del modelo
El modelo fue entrenado utilizando **Google Colab**.
Se utilizó una **Red Neuronal Convolucional (CNN)** para procesar y clasificar las imágenes.

El proceso realizado fue:
1. Cargar el dataset CIFAR-10.
2. Normalizar las imágenes.
3. Crear una red neuronal convolucional.
4. Entrenar el modelo.
5. Evaluar su funcionamiento.
6. Realizar predicciones de prueba.
7. Guardar el modelo en formato `.keras`.
cifar10.keras

## Funcionamiento de la aplicación
La aplicación desarrollada en Streamlit permite al usuario:
* Subir una imagen en formato JPG, JPEG o PNG.
* Tomar una fotografía utilizando la cámara.
* Visualizar la imagen seleccionada.
* Analizar la imagen mediante el modelo entrenado.
* Mostrar el objeto identificado.
* Mostrar el porcentaje de confianza de la predicción.
* Mostrar las tres categorías con mayor probabilidad.
