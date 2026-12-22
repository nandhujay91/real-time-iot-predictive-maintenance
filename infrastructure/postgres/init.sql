
-- =====================================================
-- Industrial IoT Predictive Maintenance
-- PostgreSQL Database Initialization
-- =====================================================

-- 1. Machines
CREATE TABLE IF NOT EXISTS machines (
    machine_id VARCHAR(100) PRIMARY KEY,
    machine_name VARCHAR(255) NOT NULL,
    machine_type VARCHAR(100),
    location VARCHAR(255),
    installation_date DATE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Sensor metadata
CREATE TABLE IF NOT EXISTS sensors (
    sensor_id VARCHAR(100) PRIMARY KEY,
    machine_id VARCHAR(100) NOT NULL
        REFERENCES machines(machine_id),
    sensor_type VARCHAR(100) NOT NULL,
    unit VARCHAR(50),
    sampling_rate_hz NUMERIC(10, 3),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Raw sensor events
CREATE TABLE IF NOT EXISTS sensor_events (
    event_id BIGSERIAL PRIMARY KEY,
    event_uuid UUID NOT NULL UNIQUE,
    machine_id VARCHAR(100) NOT NULL
        REFERENCES machines(machine_id),
    sensor_id VARCHAR(100) NOT NULL
        REFERENCES sensors(sensor_id),
    event_timestamp TIMESTAMPTZ NOT NULL,
    sensor_value DOUBLE PRECISION NOT NULL,
    unit VARCHAR(50),
    quality_status VARCHAR(30) NOT NULL DEFAULT 'valid',
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Machine predictions
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    machine_id VARCHAR(100) NOT NULL
        REFERENCES machines(machine_id),
    prediction_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_name VARCHAR(150) NOT NULL,
    model_version VARCHAR(50),
    anomaly_score DOUBLE PRECISION,
    predicted_status VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Maintenance alerts
CREATE TABLE IF NOT EXISTS maintenance_alerts (
    alert_id BIGSERIAL PRIMARY KEY,
    machine_id VARCHAR(100) NOT NULL
        REFERENCES machines(machine_id),
    prediction_id BIGINT
        REFERENCES predictions(prediction_id),
    alert_type VARCHAR(100) NOT NULL,
    severity VARCHAR(30) NOT NULL,
    message TEXT NOT NULL,
    alert_status VARCHAR(30) NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ
);

-- =====================================================
-- INDEXES
-- =====================================================

CREATE INDEX IF NOT EXISTS idx_sensor_events_machine_time
    ON sensor_events (machine_id, event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_sensor_events_sensor_time
    ON sensor_events (sensor_id, event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_machine_time
    ON predictions (machine_id, prediction_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_machine_status
    ON maintenance_alerts (machine_id, alert_status);

CREATE INDEX IF NOT EXISTS idx_alerts_created_at
    ON maintenance_alerts (created_at DESC);

-- =====================================================
-- INITIAL DATABASE STATUS
-- =====================================================

SELECT 'IoT Predictive Maintenance database initialized' AS status;
