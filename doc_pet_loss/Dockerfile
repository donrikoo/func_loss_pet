FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY loss_functions.py .

CMD ["python", "loss_functions.py"]
