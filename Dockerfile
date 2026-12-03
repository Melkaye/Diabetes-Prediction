FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/
COPY models/ models/
ENV PORT=7860 MODEL_PATH=models/model.joblib
EXPOSE 7860
CMD ["python", "src/app.py"]
