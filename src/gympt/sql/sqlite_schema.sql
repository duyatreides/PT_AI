-- SQLite: chỉ dùng để dev/test. Production dùng Oracle.
CREATE TABLE IF NOT EXISTS athlete (
  athlete_id          INTEGER PRIMARY KEY AUTOINCREMENT,
  username            TEXT NOT NULL UNIQUE,
  full_name           TEXT,
  height_cm           REAL,
  weight_kg           REAL,
  body_fat_pct        REAL,
  age                 INTEGER,
  sex                 TEXT,
  goal                TEXT DEFAULT 'cut',
  target_deficit_kcal REAL DEFAULT 400,
  metabolism_factor   REAL DEFAULT 1.0,
  is_demo             INTEGER DEFAULT 0 NOT NULL,
  created_at          TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS user_account (
  user_id              INTEGER PRIMARY KEY AUTOINCREMENT,
  athlete_id           INTEGER NOT NULL UNIQUE REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  username             TEXT NOT NULL UNIQUE,
  email                TEXT NOT NULL UNIQUE,
  password_hash        TEXT NOT NULL,
  status               TEXT DEFAULT 'pending' NOT NULL,
  active_session_token TEXT,
  active_session_at    TEXT,
  last_login_at        TEXT,
  login_count          INTEGER DEFAULT 0 NOT NULL,
  reset_code_hash      TEXT,
  reset_expires_at     TEXT,
  reset_code_plain     TEXT,
  approved_by          TEXT,
  approved_at          TEXT,
  created_at           TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_log (
  log_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  athlete_id        INTEGER NOT NULL REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  log_date          TEXT NOT NULL,
  steps             INTEGER DEFAULT 0 NOT NULL,
  cardio_minutes    REAL DEFAULT 0 NOT NULL,
  cardio_type       TEXT DEFAULT 'brisk_walk',
  calories_in       REAL,
  weight_kg         REAL,
  watch_active_kcal REAL,
  avg_hr            REAL,
  notes             TEXT,
  updated_at      TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL,
  UNIQUE (athlete_id, log_date)
);

CREATE TABLE IF NOT EXISTS model_version (
  model_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  model_name    TEXT NOT NULL,
  exercise_code TEXT DEFAULT 'push_press' NOT NULL,
  version_no    INTEGER NOT NULL,
  algo          TEXT,
  n_reps        INTEGER,
  n_coach_reps  INTEGER,
  n_sessions    INTEGER,
  alpha         REAL,
  is_active     INTEGER DEFAULT 0 NOT NULL,
  validated     INTEGER DEFAULT 0 NOT NULL,
  sha256        TEXT,
  metrics_json  TEXT,
  features_json TEXT,
  artifact      BLOB NOT NULL,
  created_at    TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL,
  UNIQUE (model_name, version_no)
);

CREATE TABLE IF NOT EXISTS exercise_def (
  exercise_code TEXT PRIMARY KEY,
  name          TEXT NOT NULL,
  spec_json     TEXT NOT NULL,
  updated_at    TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS training_session (
  session_id       INTEGER PRIMARY KEY AUTOINCREMENT,
  athlete_id       INTEGER NOT NULL REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  exercise_code    TEXT NOT NULL,
  source_type      TEXT,
  source_ref       TEXT,
  recorded_at      TEXT NOT NULL,
  height_cm        REAL,
  fps              REAL,
  frames           INTEGER,
  detection_rate   REAL,
  side             TEXT,
  px_per_cm        REAL,
  variant          TEXT,
  med_knee         REAL,
  speed_drop_pct   REAL,
  avg_score        REAL,
  rule_avg_score   REAL,
  analyzer_version TEXT,
  model_id         INTEGER REFERENCES model_version(model_id),
  quality_json         TEXT,
  calibration_json     TEXT,
  load_kg              REAL,
  rpe                  REAL,
  rest_sec             INTEGER,
  session_goal         TEXT,
  sleep_hours          REAL,
  energy_level         INTEGER,
  pain_area            TEXT,
  body_weight_kg       REAL,
  workout_context_json TEXT,
  notes                TEXT,
  created_at           TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_session_athlete ON training_session (athlete_id, recorded_at);

CREATE TABLE IF NOT EXISTS session_pose (
  session_id INTEGER PRIMARY KEY REFERENCES training_session(session_id) ON DELETE CASCADE,
  pose_blob  BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS rep (
  rep_id         INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id     INTEGER NOT NULL REFERENCES training_session(session_id) ON DELETE CASCADE,
  rep_no         INTEGER NOT NULL,
  t_top          REAL,
  torso_dip      REAL,
  dip_knee       REAL,
  elbow_lockout  REAL,
  knee_lockout   REAL,
  arm_top        REAL,
  bar_foot       REAL,
  lean_top       REAL,
  forearm_rack   REAL,
  lumbar         REAL,
  lowering       REAL,
  peak_speed     REAL,
  avg_speed      REAL,
  speed_ratio    REAL,
  rule_score     REAL,
  ml_score       REAL,
  final_score    REAL,
  metrics_json   TEXT,
  status_json    TEXT,
  UNIQUE (session_id, rep_no)
);

CREATE TABLE IF NOT EXISTS rep_label (
  label_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  rep_id      INTEGER NOT NULL REFERENCES rep(rep_id) ON DELETE CASCADE,
  labeler     TEXT NOT NULL,
  coach_score REAL,
  flags_json  TEXT,
  created_at  TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL,
  UNIQUE (rep_id, labeler)
);
