
#!/bin/bash

set -e

KAFKA_BROKER="kafka:9092"

echo "Waiting for Kafka broker..."

until kafka-topics --bootstrap-server "$KAFKA_BROKER" --list >/dev/null 2>&1
do
    sleep 2
done

echo "Kafka broker is ready."

kafka-topics --bootstrap-server "$KAFKA_BROKER" \
    --create \
    --if-not-exists \
    --topic industrial.sensor.events \
    --partitions 3 \
    --replication-factor 1

kafka-topics --bootstrap-server "$KAFKA_BROKER" \
    --create \
    --if-not-exists \
    --topic industrial.sensor.events.dlq \
    --partitions 1 \
    --replication-factor 1

echo "Kafka topics created successfully."
