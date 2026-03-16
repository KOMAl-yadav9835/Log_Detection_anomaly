import pandas as pd
import numpy as np
import re
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import socket
import threading

# Configure seaborn
sns.set(style="whitegrid")

# Step 1: Generate Synthetic Logs
def generate_synthetic_logs(num_logs=1000):
    import random
    import datetime

    logs = []
    status_codes = [200, 301, 404, 500]

    for _ in range(num_logs):
        ip = ".".join(map(str, (random.randint(0,255) for _ in range(4))))
        status = random.choice(status_codes)

        date = datetime.datetime.now() - datetime.timedelta(seconds=random.randint(0,100000))

        log = f'{ip} - - [{date.strftime("%d/%b/%Y:%H:%M:%S")}] "GET /index.html HTTP/1.1" {status} -'
        logs.append(log)

    return logs


# Step 2: Parse Logs
def parse_logs(logs):

    log_entries = []

    log_pattern = re.compile(
        r'(?P<ip>\d+\.\d+\.\d+\.\d+) - - \[(?P<datetime>.*?)\] "(?P<request>.*?)" (?P<status>\d+) -'
    )

    for log in logs:
        match = log_pattern.match(log)

        if match:
            log_entries.append(match.groupdict())

    df = pd.DataFrame(log_entries)

    # FIXED DATETIME ERROR
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

    df['status'] = df['status'].astype(int)

    return df


# Step 3: Feature Extraction
def extract_features(df):

    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek

    return df


# Step 4: Anomaly Detection
def detect_anomalies(df):

    features = df[['hour','day_of_week','status']]

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    model = IsolationForest(contamination=0.01, random_state=42)

    df['anomaly'] = model.fit_predict(features_scaled)

    anomalies = df[df['anomaly'] == -1]

    return anomalies


# Step 5: Visualization
def visualize_data(df):

    plt.figure(figsize=(12,6))
    sns.histplot(df['hour'], bins=24, kde=True)

    plt.title("Log Activity by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Frequency")

    plt.show()


    plt.figure(figsize=(12,6))
    sns.countplot(x='day_of_week', data=df)

    plt.title("Log Activity by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Count")

    plt.show()


# Step 6: Real-time Log Monitoring
def real_time_log_monitoring():

    server_address = ('localhost',514)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(server_address)

    def handle_logs():

        while True:

            data,address = sock.recvfrom(4096)

            log = data.decode('utf-8')

            parsed = parse_logs([log])

            parsed = extract_features(parsed)

            anomalies = detect_anomalies(parsed)

            if not anomalies.empty:
                print("⚠️ Anomaly Detected:")
                print(anomalies)

    thread = threading.Thread(target=handle_logs)
    thread.daemon = True
    thread.start()


# MAIN FUNCTION
def main():

    print("Generating Logs...")

    logs = generate_synthetic_logs()

    print("Parsing Logs...")

    parsed_logs = parse_logs(logs)

    parsed_logs = extract_features(parsed_logs)

    print("Running Anomaly Detection...")

    anomalies = detect_anomalies(parsed_logs)

    visualize_data(parsed_logs)

    print("\nDetected Anomalies:")

    print(anomalies[['ip','datetime','status']])


if __name__ == "__main__":
    main()