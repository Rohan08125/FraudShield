FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY shield shield
COPY artifacts artifacts
COPY .streamlit .streamlit
COPY dashboard.py .
CMD ["uvicorn", "shield.api:app", "--host", "0.0.0.0"]
