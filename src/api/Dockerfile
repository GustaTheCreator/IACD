FROM python:3.11-slim

WORKDIR /app

# Copiar requirements
COPY requirements.txt .

# Instalar dependências
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código fonte
COPY src/ ./src/

# Criar diretório para modelos
RUN mkdir -p /app/models

# Expor porta da API
EXPOSE 8000

# Comando para rodar a API
CMD ["uvicorn", "src.api.api:app", "--host", "0.0.0.0", "--port", "8000"]
