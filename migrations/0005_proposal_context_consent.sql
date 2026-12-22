-- Privacy-first group message context samples for proposals (require explicit user consent before LLM exposure)

ALTER TABLE proposals ADD COLUMN pending_context_json TEXT;
ALTER TABLE proposals ADD COLUMN context_consent_status TEXT NOT NULL DEFAULT 'none';
