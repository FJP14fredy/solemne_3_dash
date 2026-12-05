# Solemne III, Grupo 4: intención de compra online

Dashboard en Streamlit y Plotly. Datos: https://doi.org/10.24432/C5F88Q (CC BY 4.0).

## Ejecutar localmente
Requiere Python 3.13.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Reproducir los datos
Ejecutar el cuaderno en Google Colab. Descarga `salida_dashboard.zip`; sus archivos reemplazan `data/` y `resultados.json`.

## Publicar en Streamlit Community Cloud
1. Subir el contenido de esta carpeta a un repositorio de GitHub.
2. En share.streamlit.io crear una app desde el repositorio, con `app.py` como archivo principal.
3. En las opciones avanzadas elegir Python 3.13.
4. Dejarla pública y comprobar el enlace en una ventana de incógnito.

## Archivos
- `app.py`: dashboard
- `core.py`: variables nuevas, preprocesamiento y validación
- `data/`: particiones de entrenamiento y prueba exportadas por el cuaderno
- `resultados.json`: modelo, umbral y métricas exportadas por el cuaderno
