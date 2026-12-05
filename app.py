import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score
from sklearn.tree import DecisionTreeClassifier

from core import RAW_INPUTS, COUNTS, DURATIONS, MONTHS, VISITORS, CODES, add_features, make_pipeline, validate

BASE = Path(__file__).parent
st.set_page_config(page_title="Intención de compra online", layout="wide")


@st.cache_data
def load():
    train = pd.read_csv(BASE / "data" / "train.csv")
    test = pd.read_csv(BASE / "data" / "test.csv")
    res = json.loads((BASE / "resultados.json").read_text(encoding="utf-8"))
    return train, test, res


@st.cache_resource
def fit():
    train, _, res = load()
    forest = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=res["semilla"], n_jobs=-1, **res["params"])
    return make_pipeline(forest).fit(train.drop(columns="Revenue"), train.Revenue)


train, test, res = load()
model = fit()
test = test.assign(prob=model.predict_proba(test.drop(columns="Revenue"))[:, 1])

st.title("¿Qué sesiones conviene priorizar?")
st.write("Apoyo a la jefatura de marketing digital para decidir a qué sesiones de una tienda online "
         "destinar una acción comercial de bajo costo. Grupo 4.")
st.caption("Fuente: Sakar, C. y Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI, "
           "https://doi.org/10.24432/C5F88Q (CC BY 4.0). Sesiones de un período de un año.")

st.sidebar.header("Controles de exploración")
months = st.sidebar.multiselect("Mes", MONTHS, default=MONTHS)
visitors = st.sidebar.multiselect("Tipo de visitante", VISITORS, default=VISITORS)
threshold = st.sidebar.slider("Umbral de probabilidad (puntaje)", 0.05, 0.95, round(float(res["umbral"]), 3), 0.001, format="%.3f")
st.sidebar.caption(f"Umbral elegido en entrenamiento: {res['umbral']:.3f}. Moverlo es solo exploratorio.")

full = (test.prob >= res["umbral"]).astype(int)
official = {"precision": precision_score(test.Revenue, full, zero_division=0), "recall": recall_score(test.Revenue, full),
            "f1": f1_score(test.Revenue, full), "pr_auc": average_precision_score(test.Revenue, test.prob)}
if any(abs(official[k] - res["metricas"][k]) > 0.005 for k in official):
    st.warning("Las métricas de la aplicación no coinciden con las del cuaderno. Revise las versiones de las librerías y los archivos exportados.")

best = test.nlargest(int(len(test) * 0.2), "prob")
st.info(f"**Hallazgo principal:** el 20 % de sesiones de prueba con mayor puntaje concentra el "
        f"{best.Revenue.sum() / test.Revenue.sum():.0%} de las compras. **Implicación:** probar primero la acción comercial "
        "en ese grupo, con un piloto controlado antes de aplicarla.")

tab_results, tab_explore, tab_new = st.tabs(["Resultados del modelo", "Explorar segmentos", "Evaluar sesiones nuevas"])
view = test[test.Month.isin(months) & test.VisitorType.isin(visitors)]

with tab_results:
    st.subheader(f"Desempeño oficial: {res['modelo']} en el conjunto de prueba ({len(test)} sesiones)")
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [("Precisión", "precision"), ("Recall", "recall"), ("F1", "f1"), ("PR-AUC", "pr_auc")]):
        col.metric(label, f"{official[key]:.3f}")
    met = {k: "cumplido" if official[k] >= v else "no cumplido" for k, v in [("recall", 0.70), ("precision", 0.30)]}
    st.write(f"Criterio de éxito: recall ≥ 0,70 ({met['recall']}) y precisión ≥ 0,30 ({met['precision']}).")
    st.write(f"**Cómo leerlo:** de cada 100 compras, el modelo detecta cerca de {official['recall'] * 100:.0f}; "
             f"de cada 100 sesiones marcadas, cerca de {official['precision'] * 100:.0f} terminaron en compra. "
             "F1 resume ambas; PR-AUC mide el orden de los puntajes en todos los umbrales.")

    base = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=res["semilla"])
    base = make_pipeline(base).fit(train.drop(columns="Revenue"), train.Revenue)
    base_prob = base.predict_proba(test[train.columns.drop("Revenue")])[:, 1]
    base_pred = (base_prob >= 0.5).astype(int)
    compare = pd.DataFrame(
        {"Línea base (árbol)": [precision_score(test.Revenue, base_pred), recall_score(test.Revenue, base_pred),
                                f1_score(test.Revenue, base_pred), average_precision_score(test.Revenue, base_prob)],
         res["modelo"]: [official[k] for k in ["precision", "recall", "f1", "pr_auc"]]},
        index=["Precisión", "Recall", "F1", "PR-AUC"])
    st.dataframe(compare.round(3))

    st.subheader("Selección actual")
    st.write(f"Meses: {', '.join(months) or 'ninguno'}. Visitantes: {', '.join(visitors) or 'ninguno'}. "
             f"Umbral: {threshold:.3f}. Sesiones de prueba: {len(view)}.")
    if view.empty:
        st.warning("No hay sesiones con esta selección. Agregue al menos un mes y un tipo de visitante.")
    else:
        pred = (view.prob >= threshold).astype(int)
        cols = st.columns(4)
        cols[0].metric("Sesiones marcadas", f"{pred.mean():.1%}")
        cols[1].metric("Precisión", f"{precision_score(view.Revenue, pred, zero_division=0):.3f}" if pred.sum() else "sin marcadas")
        cols[2].metric("Recall", f"{recall_score(view.Revenue, pred, zero_division=0):.3f}" if view.Revenue.sum() else "sin compras")
        cols[3].metric("F1", f"{f1_score(view.Revenue, pred, zero_division=0):.3f}")
        if len(view) < 100 or view.Revenue.sum() < 20:
            st.info("Subconjunto pequeño: interprete estas cifras con cautela.")
        matrix = confusion_matrix(view.Revenue, pred, labels=[0, 1])
        names = ["No compra", "Compra"]
        fig = px.imshow(matrix, x=names, y=names, text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "Predicho", "y": "Real", "color": "Sesiones"}, title="Matriz de confusión (sesiones)")
        st.plotly_chart(fig)
        st.caption("Abajo a la izquierda: compras que el modelo no detecta. Arriba a la derecha: avisos a quienes no compraron.")

    imp = pd.Series(res["importancia"]).sort_values()
    st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="Variables que más aportan (todo el conjunto de prueba)",
                           labels={"x": "Caída de PR-AUC al permutar", "y": "Variable"}))
    st.caption("La importancia describe asociación en el modelo, no causalidad.")

with tab_explore:
    if view.empty:
        st.warning("No hay sesiones con esta selección.")
    else:
        top = view.nlargest(max(1, int(len(view) * 0.2)), "prob")
        if view.Revenue.sum():
            st.subheader("Hallazgo para la selección")
            st.write(f"El 20 % de sesiones con mayor puntaje concentra **{top.Revenue.sum() / view.Revenue.sum():.0%}** "
                     f"de las compras (tasa de compra {top.Revenue.mean():.1%} frente a {view.Revenue.mean():.1%} en la selección).")
            st.write("Implicación: con presupuesto limitado, conviene probar la intervención primero en ese grupo, mediante un piloto controlado.")
        else:
            st.info("No hay compras en esta selección.")
        rate = view.groupby("Month").Revenue.agg(["mean", "size"]).reindex(MONTHS).dropna().reset_index()
        rate["Tasa de compra (%)"] = rate["mean"] * 100
        st.plotly_chart(px.bar(rate, x="Month", y="Tasa de compra (%)", hover_data={"size": True},
                               title="Tasa de compra observada por mes", labels={"Month": "Mes", "size": "Sesiones"}))
        scored = view.assign(Resultado=view.Revenue.map({0: "No compra", 1: "Compra"}))
        fig = px.histogram(scored, x="prob", color="Resultado", nbins=30, barmode="overlay",
                           title="Puntaje del modelo según resultado real", labels={"prob": "Puntaje (0 a 1)"})
        fig.add_vline(x=threshold, line_dash="dash")
        fig.update_yaxes(title="Sesiones")
        st.plotly_chart(fig)
        st.caption("El solapamiento explica las falsas alarmas. El puntaje no está calibrado: no es una probabilidad real de compra.")

with tab_new:
    def show(raw):
        clean, errors = validate(raw)
        if errors:
            st.error("No se pudo evaluar. Corrija lo siguiente:\n\n" + "\n".join(f"- {e}" for e in errors))
            return
        prob = model.predict_proba(add_features(clean))[:, 1]
        out = clean.assign(puntaje=prob.round(3), prediccion=["Compra" if p >= res["umbral"] else "No compra" for p in prob])
        st.success(f"{len(out)} sesión(es) evaluada(s) con el umbral oficial {res['umbral']:.3f}.")
        st.dataframe(out[["puntaje", "prediccion"] + RAW_INPUTS])
        st.download_button("Descargar resultados", out.to_csv(index=False), "predicciones.csv", "text/csv")

    mode = st.radio("Forma de ingreso", ["Formulario", "Archivo CSV"], horizontal=True)
    if mode == "Formulario":
        with st.form("session"):
            row = {}
            left, middle, right = st.columns(3)
            for count, duration, label, n, secs in zip(COUNTS, DURATIONS, ["administrativas", "informativas", "de producto"], [2, 0, 20], [40, 0, 600]):
                row[count] = left.text_input(f"Páginas {label}", str(n))
                row[duration] = middle.text_input(f"Tiempo en páginas {label} (segundos)", str(secs))
            row["BounceRates"] = left.text_input("Tasa de rebote (0 a 0.2)", "0.005")
            row["ExitRates"] = middle.text_input("Tasa de salida (0 a 0.2)", "0.025")
            row["SpecialDay"] = left.text_input("Cercanía a fecha especial (0 a 1)", "0")
            row["Month"] = right.selectbox("Mes", MONTHS, index=MONTHS.index("Nov"))
            row["VisitorType"] = right.selectbox("Tipo de visitante", VISITORS)
            row["Weekend"] = right.selectbox("¿Fin de semana?", ["FALSE", "TRUE"])
            for code, (low, high) in CODES.items():
                row[code] = right.text_input(f"{code} (código {low} a {high})", "2")
            if st.form_submit_button("Evaluar sesión"):
                show(pd.DataFrame([row]))
    else:
        st.write("Columnas requeridas: " + ", ".join(RAW_INPUTS))
        st.download_button("Descargar plantilla", test[RAW_INPUTS].head(3).to_csv(index=False), "plantilla.csv", "text/csv")
        file = st.file_uploader("CSV separado por comas o punto y coma", type="csv")
        if file is not None:
            try:
                data = pd.read_csv(file)
                if data.shape[1] == 1:  # Excel en español: separado por punto y coma
                    file.seek(0)
                    data = pd.read_csv(file, sep=";", decimal=",")
            except Exception:
                st.error("El archivo no se pudo leer. Guárdelo como CSV UTF-8.")
            else:
                show(data)

st.divider()
st.caption("Límites: datos de un solo sitio y un año, sin enero ni abril; las variables de navegación se acumulan durante la sesión "
           "y el modelo no se probó con sesiones parciales; no demuestra que una intervención aumente las ventas.")
