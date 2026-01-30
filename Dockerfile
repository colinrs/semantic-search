FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5566

CMD ["gunicorn", "--bind", "0.0.0.0:5566", "--workers", "2", "--threads", "4", "app:create_app()"]