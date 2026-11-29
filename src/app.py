import os
import time
 
import psycopg
import streamlit as st
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
 
DSN = os.getenv(
    "PGVECTOR_DSN",
    "host=localhost port=5432 dbname=vectordb user=postgres password=postgres",
)
TABLA = "documentos_leyes"
MODELO = "intfloat/multilingual-e5-small"
 
st.set_page_config(page_title="Buscador de leyes laborales", page_icon="⚖️", layout="wide")
 
 
@st.cache_resource
def cargar_modelo():
    return SentenceTransformer(MODELO)
 
 
@st.cache_resource
def conectar():
    conn = psycopg.connect(DSN, autocommit=True)
    register_vector(conn)
    conn.execute("SET hnsw.ef_search = 64")
    try:
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
    except Exception:
        pass
    return conn
 
 
@st.cache_data
def valores(columna):
    conn = conectar()
    filas = conn.execute(f"SELECT DISTINCT {columna} FROM {TABLA} ORDER BY 1").fetchall()
    return [f[0] for f in filas]
 
 
def buscar(pregunta, k, categoria, documento):
    modelo, conn = cargar_modelo(), conectar()
    v = modelo.encode(f"query: {pregunta}", normalize_embeddings=True).astype("float32")
 
    condiciones, params = [], [v]
    if categoria != "Todas":
        condiciones.append("categoria = %s")
        params.append(categoria)
    if documento != "Todos":
        condiciones.append("documento = %s")
        params.append(documento)
    where = f"WHERE {' AND '.join(condiciones)}" if condiciones else ""
    params.extend([v, k])
 
    t0 = time.perf_counter()
    filas = conn.execute(
        f"""
        SELECT 1 - (vector <=> %s::vector) AS sim, documento, categoria,
               articulo, pagina, contenido
        FROM {TABLA} {where}
        ORDER BY vector <=> %s::vector
        LIMIT %s
        """,
        params,
    ).fetchall()
    return filas, (time.perf_counter() - t0) * 1000
 
 
# ---------- Estilos ----------
st.markdown(
    """
    <style>
    /* Ocultar menú, botón Deploy y pie de página */
    #MainMenu, footer, [data-testid="stToolbar"] {display: none;}
 
    /* Título con degradado morado */
    .titulo {
        font-size: 2.6rem !important; font-weight: 800 !important; margin: 0 !important;
        background: linear-gradient(90deg, #C4B5FD, #A78BFA, #8B5CF6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .subtitulo {color: #A78BFA; font-size: 1.05rem; margin-bottom: 1.5rem;}
 
    /* Tarjetas de resultados */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #4C3A7A; border-radius: 14px;
        background: #1F1636;
        transition: transform .15s, border-color .15s;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #A78BFA; transform: translateY(-2px);
    }
 
    /* Barra lateral */
    [data-testid="stSidebar"] {border-right: 1px solid #4C3A7A;}
    </style>
 
    <h1 class="titulo">⚖️ Buscador de leyes laborales</h1>
    <p class="subtitulo">Haz tu pregunta en lenguaje natural y encuentra el artículo que la responde.</p>
    """,
    unsafe_allow_html=True,
)
 
# ---------- Interfaz ----------
with st.sidebar:
    st.header("Filtros")
    k = st.slider("Resultados (Top-K)", 1, 10, 5)
    categoria = st.selectbox("Categoría", ["Todas"] + valores("categoria"))
    documento = st.selectbox("Documento", ["Todos"] + valores("documento"))
 
pregunta = st.text_input(
    "Escribe tu pregunta",
    placeholder="Ej: ¿Cuántos días de vacaciones me corresponden?",
)
 
if pregunta:
    with st.spinner("Buscando..."):
        filas, ms = buscar(pregunta, k, categoria, documento)
 
    st.success(f"{len(filas)} resultados en {ms:.1f} ms (solo la consulta a pgvector)")
 
    for i, (sim, doc, cat, art, pag, texto) in enumerate(filas, start=1):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.subheader(f"{i}. {doc}")
            c1.caption(f"{cat} · Art. {art} · pág. {pag}")
            c2.metric("Similitud (coseno)", f"{sim:.3f}")
            with st.expander("Ver texto completo", expanded=(i == 1)):
                st.write(texto)