FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y nodejs npm

WORKDIR /app

# Build Frontend
COPY frontend/package*.json ./frontend/
RUN cd frontend && npm install
COPY frontend/ ./frontend/
RUN cd frontend && npm run build

# Setup Backend
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Run
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["python", "backend/main.py"]
