CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Teams
CREATE TABLE IF NOT EXISTS teams (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    rpm_limit INTEGER NOT NULL DEFAULT 60,
    budget_inr NUMERIC(12, 4) NOT NULL DEFAULT 1000.0000,
    spent_inr NUMERIC(12, 6) NOT NULL DEFAULT 0.000000,
    routing_policy TEXT NOT NULL DEFAULT 'auto',
    blocked_topics TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. API Keys
CREATE TABLE IF NOT EXISTS api_keys (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    key_hash TEXT UNIQUE NOT NULL,
    key_prefix TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash) WHERE is_active = TRUE;

-- 3. Versioned Prompt Registry
CREATE TABLE IF NOT EXISTS prompts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug TEXT NOT NULL,
    version INTEGER NOT NULL,
    template TEXT NOT NULL,
    is_live BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (slug, version)
);

CREATE INDEX IF NOT EXISTS idx_prompts_slug_live ON prompts (slug, is_live);

-- 4. Semantic Cache (team-isolated, 384-dim all-MiniLM-L6-v2)
CREATE TABLE IF NOT EXISTS semantic_cache (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    embedding vector(384) NOT NULL,
    request_model TEXT NOT NULL,
    response_json JSONB NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_hnsw
    ON semantic_cache USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_team_expires
    ON semantic_cache (team_id, expires_at);

-- 5. Async Observability Traces
CREATE TABLE IF NOT EXISTS traces (
    trace_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID REFERENCES teams(id) ON DELETE SET NULL,
    route_policy TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_inr NUMERIC(12, 6) NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    status_code INTEGER NOT NULL DEFAULT 200,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_team_created ON traces (team_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces (created_at DESC);

-- 6. Offline Eval Runs
CREATE TABLE IF NOT EXISTS eval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prompt_slug TEXT NOT NULL,
    version INTEGER NOT NULL,
    model TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    accuracy DOUBLE PRECISION,
    avg_latency_ms DOUBLE PRECISION,
    total_cost_inr NUMERIC(12, 6),
    details JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
