
FROM python:3.11-slim

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip

COPY requirements.txt .

# Install CPU-only PyTorch first
RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu

# Install the remaining project dependencies
RUN pip install --no-cache-dir --timeout=120 --retries=5 -r requirements.txt

# Pin compatible PyMilvus dependencies
RUN pip install --no-cache-dir "marshmallow==3.21.3" "setuptools==80.9.0"


COPY ./app ./app
COPY ./mcp_server ./mcp_server


EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
