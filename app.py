import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Configuración de la página
st.set_page_config(
    page_title="Clasificador de Imágenes",
    page_icon="",
    layout="centered"
)

# Clases de CIFAR-10
CLASES = [
    "Avión",
    "Automóvil",
    "Pájaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camión"
]

# Cargar modelo
@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model(
        "modelo_cifar10.keras",
        compile=False
    )

modelo = cargar_modelo()

# Encabezado
st.title("Clasificador de Imágenes - Ángel Gómez")

st.divider()

# Seleccionar origen de imagen
opcion = st.radio(
    "Selecciona cómo deseas ingresar la imagen:",
    ["Subir una imagen", "Usar la cámara"]
)

imagen_archivo = None

if opcion == "Subir una imagen":
    imagen_archivo = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png"]
    )

else:
    imagen_archivo = st.camera_input(
        "Toma una fotografía"
    )

# Procesar imagen
if imagen_archivo is not None:

    imagen = Image.open(imagen_archivo).convert("RGB")

    st.subheader("Imagen seleccionada")
    st.image(
        imagen,
        caption="Imagen a analizar",
        use_container_width=True
    )

    if st.button("Analizar imagen", type="primary"):

        with st.spinner("Analizando imagen..."):

            # Redimensionar al tamaño usado por CIFAR-10
            imagen_procesada = imagen.resize((32, 32))

            # Convertir a arreglo
            arreglo = np.array(imagen_procesada)

            # Normalizar entre 0 y 1
            arreglo = arreglo.astype("float32") / 255.0

            # Agregar dimensión del batch
            arreglo = np.expand_dims(arreglo, axis=0)

            # Realizar predicción
            prediccion = modelo.predict(arreglo, verbose=0)[0]

            clase = np.argmax(prediccion)
            confianza = prediccion[clase] * 100

        st.success("Análisis completado")

        st.subheader("Resultado")

        st.metric(
            label="Objeto identificado",
            value=CLASES[clase]
        )

        st.metric(
            label="Confianza del modelo",
            value=f"{confianza:.2f}%"
        )

        # Mostrar las 3 probabilidades más altas
        st.subheader("Principales predicciones")

        indices = np.argsort(prediccion)[::-1][:3]

        for indice in indices:
            porcentaje = prediccion[indice] * 100

            st.write(
                f"**{CLASES[indice]}:** {porcentaje:.2f}%"
            )

            st.progress(float(prediccion[indice]))

st.divider()