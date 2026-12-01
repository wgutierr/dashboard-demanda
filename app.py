"""Dashboard de demanda e inventarios con datos aleatorios (10 columnas x 1000 muestras)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

N_MUESTRAS = 1000
AZUL = "#257de0"
NARANJA = "#f47230"

st.set_page_config(page_title="Demanda e inventarios", page_icon="📦", layout="wide")


# ---------- Datos ----------
@st.cache_data
def generar_datos(semilla: int, n: int = N_MUESTRAS) -> pd.DataFrame:
    """Genera n registros sintéticos. La misma semilla produce los mismos datos."""
    rng = np.random.default_rng(semilla)

    # Cada SKU tiene categoría, demanda base y costo fijos
    categorias = ["Alimentos", "Bebidas", "Aseo", "Cuidado personal"]
    maestro = pd.DataFrame(
        {
            "sku": [f"SKU-{i:03d}" for i in range(1, 51)],
            "categoria": rng.choice(categorias, 50),
            "demanda_base": rng.integers(40, 400, 50),
            "costo_unitario": rng.integers(15, 800, 50) * 100,  # COP
        }
    )
    filas = maestro.iloc[rng.integers(0, len(maestro), n)].reset_index(drop=True)

    fechas = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    demanda = rng.poisson(filas["demanda_base"].to_numpy())
    pronostico = np.clip(demanda * rng.normal(1.03, 0.20, n), 0, None).round().astype(int)
    inventario = (demanda * rng.uniform(0.2, 3.0, n)).round().astype(int)

    df = pd.DataFrame(
        {
            "fecha": rng.choice(fechas, n),
            "sku": filas["sku"],
            "categoria": filas["categoria"],
            "bodega": rng.choice(["Medellín", "Bogotá", "Cali", "Barranquilla"], n),
            "demanda": demanda,
            "pronostico": pronostico,
            "inventario": inventario,
            "lead_time_dias": rng.integers(2, 31, n),
            "costo_unitario": filas["costo_unitario"],
            "valor_inventario": inventario * filas["costo_unitario"].to_numpy(),
        }
    )
    return df.sort_values("fecha").reset_index(drop=True)


def metricas_error(df: pd.DataFrame) -> tuple[float, float]:
    """WMAPE y sesgo ponderado. Sesgo positivo = sobrepronóstico."""
    total = df["demanda"].sum()
    if total == 0:
        return np.nan, np.nan
    error = df["pronostico"] - df["demanda"]
    return error.abs().sum() / total, error.sum() / total


# ---------- Barra lateral ----------
st.sidebar.header("Controles")
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
datos = generar_datos(int(semilla))

categorias_sel = st.sidebar.multiselect(
    "Categoría", sorted(datos["categoria"].unique()), placeholder="Todas"
)
bodegas_sel = st.sidebar.multiselect(
    "Bodega", sorted(datos["bodega"].unique()), placeholder="Todas"
)

df = datos
if categorias_sel:
    df = df[df["categoria"].isin(categorias_sel)]
if bodegas_sel:
    df = df[df["bodega"].isin(bodegas_sel)]

# ---------- Encabezado e indicadores ----------
st.title("📦 Dashboard de demanda e inventarios")
st.caption("Datos sintéticos generados aleatoriamente. No representan una empresa real.")

if df.empty:
    st.warning("No hay registros con esos filtros.")
    st.stop()

wmape, sesgo = metricas_error(df)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Registros", f"{len(df):,}")
c2.metric("Demanda total (und)", f"{df['demanda'].sum():,}")
c3.metric("WMAPE", f"{wmape:.1%}")
c4.metric("Sesgo", f"{sesgo:+.1%}", help="(Pronóstico - Demanda) / Demanda")
c5.metric("Lead time promedio", f"{df['lead_time_dias'].mean():.1f} días")

# ---------- Gráficos ----------
mensual = df.groupby(df["fecha"].dt.to_period("M"))[["demanda", "pronostico"]].sum()
mensual.index = mensual.index.to_timestamp()

st.subheader("Demanda real vs. pronóstico por mes (unidades)")
fig = go.Figure()
fig.add_scatter(
    x=mensual.index, y=mensual["demanda"], name="Demanda",
    mode="lines+markers", line=dict(color=AZUL, width=2), marker=dict(size=8),
)
fig.add_scatter(
    x=mensual.index, y=mensual["pronostico"], name="Pronóstico",
    mode="lines+markers", line=dict(color=NARANJA, width=2, dash="dash"), marker=dict(size=8),
)
fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.15))
fig.update_xaxes(tickformat="%m-%Y", dtick="M1")
fig.update_yaxes(rangemode="tozero")
st.plotly_chart(fig, width="stretch")

izq, der = st.columns(2)

with izq:
    st.subheader("WMAPE por categoría")
    por_categoria = pd.DataFrame(
        [(cat, metricas_error(g)[0]) for cat, g in df.groupby("categoria")],
        columns=["categoria", "wmape"],
    ).sort_values("wmape")
    fig = px.bar(por_categoria, x="wmape", y="categoria", orientation="h", text_auto=".1%")
    fig.update_traces(marker_color=AZUL)
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None, bargap=0.35)
    st.plotly_chart(fig, width="stretch")

with der:
    st.subheader("Distribución del lead time")
    fig = px.histogram(df, x="lead_time_dias")
    fig.update_traces(marker_color=AZUL, xbins=dict(start=1.5, end=30.5, size=1))
    fig.update_layout(xaxis_title="Días", yaxis_title="Registros", bargap=0.15)
    st.plotly_chart(fig, width="stretch")

# ---------- Tabla y descarga ----------
st.subheader(f"Datos ({len(df):,} filas × {df.shape[1]} columnas)")
st.dataframe(
    df,
    width="stretch",
    hide_index=True,
    column_config={
        "fecha": st.column_config.DateColumn("fecha", format="YYYY-MM-DD"),
        "costo_unitario": st.column_config.NumberColumn("costo_unitario", format="$ %d"),
        "valor_inventario": st.column_config.NumberColumn("valor_inventario", format="$ %d"),
    },
)
st.download_button(
    "Descargar CSV",
    data=df.to_csv(index=False).encode("utf-8-sig"),
    file_name="datos_demanda.csv",
    mime="text/csv",
)
