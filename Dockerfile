FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY runbooks ./runbooks
COPY results ./results
ENV PYTHONPATH=/app/src
RUN python -m panicpatch.train
EXPOSE 8000
CMD ["uvicorn", "panicpatch.serve:app", "--host", "0.0.0.0", "--port", "8000"]
