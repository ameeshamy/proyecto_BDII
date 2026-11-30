# ⚖️ Buscador semántico de leyes laborales

Proyecto de Bases de Datos: búsqueda semántica sobre leyes laborales usando **PostgreSQL + pgvector**, embeddings con `intfloat/multilingual-e5-small` (384 dimensiones) e interfaz web con **Streamlit**.

Se compararon tres bases de datos vectoriales (Qdrant, Chroma y pgvector) y se eligió **pgvector** por sus mejores resultados en las pruebas y porque permite combinar similitud vectorial y filtros SQL en una sola base.

## Requisitos

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (abierto y corriendo)
- Python 3.11 o superior
- Git
- Conexión a internet la primera vez (se descarga el modelo, ~470 MB)

## Estructura del proyecto

```
proyecto/
├── docker-compose.yml        
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml          
├── data/
│   ├── raw/                  # documentos originales
│   ├── processed/            # texto limpio
│   ├── chunks/               # chunks_limpios.json
│   └── embeddings.npy        # vectores de los chunks
├── notebooks/
│   ├── 03_01_embeddings_pgvector.ipynb
│   ├── 03_01_embeddings_qdrant.ipynb
│   └── 08_prueba_ejemplo_chroma.py
└── src/
    ├── 01_extraer_y_limpiar.py
    ├── 02_chunking.py
    ├── 03_filtrar_chunks.py
    ├── 04_generar_embeddings.py  # genera data/embeddings.npy
    ├── 05_cargar_pgvector.py     # crea la tabla e índice HNSW
    ├── 06_consultas_pgvector.py  # consultas semánticas desde terminal
    ├── 07_evaluacion_pgvector.py # evaluación completa
    ├── buscar.py                 # búsqueda léxica por palabras clave sobre chunks
    └── app.py                    # interfaz web
```


## Puesta en marcha

### 1. Clonar y levantar las bases

```powershell
git clone https://github.com/ameeshamy/proyecto_BDII
cd proyecto_BDII
docker compose up -d
docker compose ps
```

Deben aparecer `qdrant`, `chroma`, `pgvector` y `adminer` en estado `running`.

Comprobaciones opcionales:

- Qdrant: http://localhost:6333/dashboard
- Chroma: http://localhost:8001/api/v2/heartbeat
- Adminer (visor web de PostgreSQL): http://localhost:8081
- pgvector:
  ```powershell
  docker compose exec pgvector psql -U postgres -d vectordb -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
  ```

### 2. Entorno de Python

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell bloquea la activación:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

### 3. Generar embeddings

```powershell
python src/04_generar_embeddings.py
```

### 4. Cargar los datos en pgvector

```powershell
python src/05_cargar_pgvector.py
```

Crea la tabla `documentos_leyes` y el índice HNSW (coseno). Al final debe mostrar el total de registros cargados.

### 5. Abrir la interfaz

```powershell
python -m streamlit run src/app.py
```

Se abre en http://localhost:8501. Escribe una pregunta, por ejemplo: *¿Cuántos días de vacaciones me corresponden?*, y usa los filtros de la barra lateral (Top-K, categoría y documento).

## Consultas desde terminal

```powershell
python src/06_consultas_pgvector.py "¿Qué pasa si me despiden sin justa causa?" --k 5
python src/06_consultas_pgvector.py "equipo de protección personal" --categoria "seguridad ocupacional"
```

## Evaluación

```powershell
python src/07_evaluacion_pgvector.py          # evaluación completa (tarda varios minutos)
python src/07_evaluacion_pgvector.py --k 3    # solo relevancia con K=3
```

Mide aciertos y MRR con K=3, 5 y 10, latencia, comparación de métricas (coseno, L2, producto interno), índices (exacta, HNSW, IVFFlat) y escalabilidad. El reporte se guarda en `resultados_evaluacion_pgvector.txt`.

> El script de evaluación funciona sin conexión a internet, así que el modelo debe estar descargado antes (basta con haber corrido `04_generar_embeddings.py` o `app.py` una vez).

## Notas

- La similitud de E5 se concentra en un rango alto (por ejemplo 0.85 a 0.88), por lo que sirve para **ordenar** resultados, no como porcentaje de certeza.
- Comandos útiles de Docker:
  - Apagar: `docker compose down`
  - Apagar y borrar datos: `docker compose down -v`
  - Ver errores: `docker compose logs pgvector`

## Problemas frecuentes

| Error | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError` | El venv no está activo | `.venv\Scripts\activate` |
| `relation "documentos_leyes" does not exist` | Falta cargar la tabla | `python src/05_cargar_pgvector.py` |
| `Connection refused` | Docker apagado | Abrir Docker Desktop y `docker compose up -d` |
| `port is already allocated` | Puerto ocupado (5432, 6333, 8001 u 8081) | Cerrar el programa que lo usa |
| Error de modelo sin conexión | Modelo no descargado | Correr `src/04_generar_embeddings.py` con internet |

## Integrantes

- Maryuri Elisabet Euceda Salazar
- Edenia Sofia Rodriguez Ortega
- Amy Alexandra Martínez Ramos
