FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
RUN pip install --no-cache-dir "numpy<2" pandas
WORKDIR /app
COPY model.py train_higgs.py ./
ENTRYPOINT ["python", "-u", "train_higgs.py"]
