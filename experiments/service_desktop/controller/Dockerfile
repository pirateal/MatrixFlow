FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY experiments/network_node/tcp_mux.py /app/tcp_mux.py
COPY experiments/service_desktop/controller/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY experiments/service_desktop/controller/ .
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn app:app --host 0.0.0.0 --port 8000"]
