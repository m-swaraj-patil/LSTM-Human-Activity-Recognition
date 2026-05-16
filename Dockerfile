FROM python:3.8-slim

WORKDIR /app

COPY . /app

RUN pip install --upgrade pip && \
    pip install "tensorflow==1.15" numpy matplotlib scikit-learn jupyter

CMD ["jupyter","nbconvert","--to","notebook","--execute","LSTM.ipynb","--output","LSTM_executed.ipynb"]
