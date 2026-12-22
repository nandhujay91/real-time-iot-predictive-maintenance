
#!/bin/bash

# =====================================================
# Industrial IoT Predictive Maintenance
# Kafka Topic Initialization
# =====================================================

set -euo pipefail

# Kafka internal Docker network listener
KAFKA_BROKER="kafka:29092"

# Verified Kafka CLI executable
KAFKA_TOPICS="/opt/kafka/bin/kafka-topics.sh"

# Topic configuration
SENSOR_TOPIC="industrial.sensor.events"
DLQ_TOPIC="industrial.sensor.events.dlq"

SENSOR_PARTITIONS=3
DLQ_PARTITIONS=1
REPLICATION_FACTOR=1

# Broker readiness settings
MAX_RETRIES=30
RETRY_INTERVAL=2

echo "================================================="
echo " Kafka Topic Initialization"
echo "================================================="

echo "Waiting for Kafka broker at ${KAFKA_BROKER}..."

for ((attempt=1; attempt<=MAX_RETRIES; attempt++)); do

    if "$KAFKA_TOPICS" \
        --bootstrap-server "$KAFKA_BROKER" \
        --list >/dev/null 2>&1; then

        echo "Kafka broker is ready."
        break
    fi

    echo "Kafka not ready. Attempt ${attempt}/${MAX_RETRIES}..."
    sleep "$RETRY_INTERVAL"

done

# Verify broker readiness
if ! "$KAFKA_TOPICS" \
    --bootstrap-server "$KAFKA_BROKER" \
    --list >/dev/null 2>&1; then

    echo "ERROR: Kafka broker did not become ready."
    exit 1
fi

echo ""
echo "Creating sensor event topic..."

"$KAFKA_TOPICS" \
    --bootstrap-server "$KAFKA_BROKER" \
    --create \
    --if-not-exists \
    --topic "$SENSOR_TOPIC" \
    --partitions "$SENSOR_PARTITIONS" \
    --replication-factor "$REPLICATION_FACTOR"

echo ""
echo "Creating dead-letter topic..."

"$KAFKA_TOPICS" \
    --bootstrap-server "$KAFKA_BROKER" \
    --create \
    --if-not-exists \
    --topic "$DLQ_TOPIC" \
    --partitions "$DLQ_PARTITIONS" \
    --replication-factor "$REPLICATION_FACTOR"

echo ""
echo "================================================="
echo " Kafka Topics Created Successfully"
echo "================================================="

echo ""
echo "Available Kafka topics:"

"$KAFKA_TOPICS" \
    --bootstrap-server "$KAFKA_BROKER" \
    --list

echo ""
echo "Kafka topic initialization completed."
