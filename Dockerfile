FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRANSITSCOPE_CACHE=/app/data/mast \
    TRANSITSCOPE_MODEL=/app/artifacts/checkpoint.pt

WORKDIR /app
RUN pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src/ src/
RUN pip install .

RUN useradd --system --create-home --uid 10001 transitscope \
    && mkdir -p /app/data/mast /app/artifacts \
    && chown -R transitscope:transitscope /app/data
COPY .streamlit/ .streamlit/
COPY ui/ ui/
COPY models/kepler-pilot.pt models/kepler-pilot.pt
COPY app.py ./

USER transitscope
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
