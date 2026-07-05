-- Phase 5: free judge signal we currently drop — arXiv's comment ("Accepted at ICML 2026")
-- and journal_ref. Mapped at fetch time, included in every relevance-judge prompt.
-- Applied to the live project as migration `0002_paper_metadata`.
alter table papers
  add column if not exists comment text,
  add column if not exists journal_ref text;
