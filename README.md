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

## Publicar en Render
New > Web Service, conectar el repositorio y completar:

- Language: Python 3
- Build Command: `pip install -r requirements.txt`
- Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- Instance Type: Free
- Variable de entorno: `PYTHON_VERSION` = `3.13.5`

En el plan gratuito el servicio se suspende tras 15 minutos sin visitas y tarda cerca de un minuto en volver.

## Archivos
- `app.py`: dashboard
- `core.py`: variables nuevas, preprocesamiento y validación
- `data/`: particiones de entrenamiento y prueba exportadas por el cuaderno
- `resultados.json`: modelo, umbral y métricas exportadas por el cuaderno
