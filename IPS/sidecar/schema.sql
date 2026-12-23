-- Portable SQLite 3 and PostgreSQL schema for AEGIS Host IPS Sidecar

CREATE TABLE IF NOT EXISTS ingested_alerts (
    id TEXT PRIMARY KEY,
    received_at DOUBLE PRECISION NOT NULL,
    event_timestamp DOUBLE PRECISION,
    src_ip TEXT,
    src_port INTEGER,
    dst_ip TEXT,
    dst_port INTEGER,
    protocol TEXT,
    tier TEXT NOT NULL,
    status TEXT NOT NULL,
    attack_score DOUBLE PRECISION NOT NULL,
    novelty_score DOUBLE PRECISION,
    alert BOOLEAN NOT NULL,
    model TEXT,
    policy TEXT,
    origin TEXT,
    raw_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingested_alerts_received_at
    ON ingested_alerts (received_at DESC);

CREATE TABLE IF NOT EXISTS ips_decisions (
    id TEXT PRIMARY KEY,
    alert_id TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    mode TEXT NOT NULL,
    action TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    tier TEXT NOT NULL,
    target_ip TEXT,
    src_port INTEGER,
    dst_ip TEXT,
    dst_port INTEGER,
    protocol TEXT,
    attack_score DOUBLE PRECISION NOT NULL,
    novelty_score DOUBLE PRECISION,
    ttl_sec INTEGER NOT NULL,
    rolling_alert_count INTEGER NOT NULL,
    reason TEXT NOT NULL,
    origin TEXT
);

CREATE INDEX IF NOT EXISTS idx_ips_decisions_created_at
    ON ips_decisions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ips_decisions_action
    ON ips_decisions (action);

CREATE TABLE IF NOT EXISTS ip_blocks (
    id TEXT PRIMARY KEY,
    ip TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    rule_names_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    tier TEXT NOT NULL,
    ttl_sec INTEGER NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    released_at DOUBLE PRECISION,
    release_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_ip_blocks_status
    ON ip_blocks (status);

CREATE INDEX IF NOT EXISTS idx_ip_blocks_ip
    ON ip_blocks (ip);

CREATE TABLE IF NOT EXISTS gateway_leases (
    id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL REFERENCES ips_decisions (id),
    src_ip TEXT NOT NULL,
    dst_ip TEXT NOT NULL,
    dst_port INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    detail TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_gateway_open_target
    ON gateway_leases (src_ip, dst_ip, dst_port)
    WHERE status IN ('planned', 'applied', 'uncertain');

CREATE TABLE IF NOT EXISTS cage_runs (
    id TEXT PRIMARY KEY,
    run_name TEXT NOT NULL,
    source_path TEXT NOT NULL,
    env_backend TEXT NOT NULL,
    red_agent TEXT NOT NULL,
    reward_mode TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    use_ids_bridge BOOLEAN NOT NULL,
    mean_reward DOUBLE PRECISION,
    mean_standard_reward DOUBLE PRECISION,
    compromise_rate DOUBLE PRECISION,
    restoration_disruption_rate DOUBLE PRECISION,
    mean_service_availability DOUBLE PRECISION,
    mean_response_latency_ms DOUBLE PRECISION,
    summary_json TEXT NOT NULL,
    recorded_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cage_runs_recorded_at
    ON cage_runs (recorded_at DESC);
