-- Oracle 12c+ (dùng IDENTITY và kiểu JSON-in-CLOB). Chạy bằng: gympt init-db

CREATE TABLE athlete (
  athlete_id          NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  username            VARCHAR2(64 CHAR) NOT NULL,
  full_name           VARCHAR2(200 CHAR),
  height_cm           NUMBER(5,1),
  weight_kg           NUMBER(5,1),
  body_fat_pct        NUMBER(4,1),
  age                 NUMBER(3),
  sex                 VARCHAR2(8 CHAR),
  goal                VARCHAR2(16 CHAR) DEFAULT 'cut',
  target_deficit_kcal NUMBER DEFAULT 400,
  metabolism_factor   NUMBER DEFAULT 1.0,
  is_demo             NUMBER(1) DEFAULT 0 NOT NULL,
  created_at          TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT uq_athlete_username UNIQUE (username)
);

CREATE TABLE user_account (
  user_id              NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  athlete_id           NUMBER NOT NULL UNIQUE REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  username             VARCHAR2(64 CHAR) NOT NULL,
  email                VARCHAR2(200 CHAR) NOT NULL,
  password_hash        VARCHAR2(256 CHAR) NOT NULL,
  status               VARCHAR2(16 CHAR) DEFAULT 'pending' NOT NULL,
  active_session_token VARCHAR2(128 CHAR),
  active_session_at    TIMESTAMP,
  last_login_at        TIMESTAMP,
  login_count          NUMBER DEFAULT 0 NOT NULL,
  reset_code_hash      VARCHAR2(256 CHAR),
  reset_expires_at     TIMESTAMP,
  reset_code_plain     VARCHAR2(32 CHAR),
  approved_by          VARCHAR2(64 CHAR),
  approved_at          TIMESTAMP,
  created_at           TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT uq_user_username UNIQUE (username),
  CONSTRAINT uq_user_email UNIQUE (email)
);

CREATE TABLE daily_log (
  log_id            NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  athlete_id        NUMBER NOT NULL REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  log_date          VARCHAR2(10 CHAR) NOT NULL,
  steps             NUMBER DEFAULT 0 NOT NULL,
  cardio_minutes    NUMBER DEFAULT 0 NOT NULL,
  cardio_type       VARCHAR2(32 CHAR) DEFAULT 'brisk_walk',
  calories_in       NUMBER,
  weight_kg         NUMBER(5,1),
  watch_active_kcal NUMBER,
  avg_hr            NUMBER,
  notes             VARCHAR2(500 CHAR),
  updated_at      TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT uq_daily_log UNIQUE (athlete_id, log_date)
);

CREATE TABLE model_version (
  model_id      NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  model_name    VARCHAR2(64 CHAR) NOT NULL,
  exercise_code VARCHAR2(32 CHAR) DEFAULT 'push_press' NOT NULL,
  version_no    NUMBER NOT NULL,
  algo          VARCHAR2(300 CHAR),
  n_reps        NUMBER,
  n_coach_reps  NUMBER,
  n_sessions    NUMBER,
  alpha         NUMBER,
  is_active     NUMBER(1) DEFAULT 0 NOT NULL,
  validated     NUMBER(1) DEFAULT 0 NOT NULL,
  sha256        VARCHAR2(64),
  metrics_json  CLOB CHECK (metrics_json IS JSON),
  features_json CLOB CHECK (features_json IS JSON),
  artifact      BLOB NOT NULL,
  created_at    TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT uq_model_version UNIQUE (model_name, version_no)
);

CREATE TABLE exercise_def (
  exercise_code VARCHAR2(32 CHAR) PRIMARY KEY,
  name          VARCHAR2(200 CHAR) NOT NULL,
  spec_json     CLOB CHECK (spec_json IS JSON) NOT NULL,
  updated_at    TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL
);

CREATE TABLE training_session (
  session_id       NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  athlete_id       NUMBER NOT NULL REFERENCES athlete(athlete_id) ON DELETE CASCADE,
  exercise_code    VARCHAR2(32 CHAR) NOT NULL,
  source_type      VARCHAR2(16 CHAR),
  source_ref       VARCHAR2(500 CHAR),
  recorded_at      TIMESTAMP NOT NULL,
  height_cm        NUMBER(5,1),
  fps              NUMBER(6,2),
  frames           NUMBER,
  detection_rate   NUMBER(5,4),
  side             VARCHAR2(8 CHAR),
  px_per_cm        NUMBER,
  variant          VARCHAR2(32 CHAR),
  med_knee         NUMBER,
  speed_drop_pct   NUMBER,
  avg_score        NUMBER,
  rule_avg_score   NUMBER,
  analyzer_version VARCHAR2(32 CHAR),
  model_id         NUMBER REFERENCES model_version(model_id),
  quality_json         CLOB CHECK (quality_json IS JSON),
  calibration_json     CLOB CHECK (calibration_json IS JSON),
  load_kg              NUMBER(6,2),
  rpe                  NUMBER(4,1),
  rest_sec             NUMBER(5),
  session_goal         VARCHAR2(32 CHAR),
  sleep_hours          NUMBER(4,1),
  energy_level         NUMBER(2),
  pain_area            VARCHAR2(200 CHAR),
  body_weight_kg       NUMBER(5,1),
  workout_context_json CLOB CHECK (workout_context_json IS JSON),
  notes                VARCHAR2(1000 CHAR),
  created_at           TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL
);

CREATE INDEX ix_session_athlete ON training_session (athlete_id, recorded_at);

CREATE TABLE session_pose (
  session_id NUMBER PRIMARY KEY REFERENCES training_session(session_id) ON DELETE CASCADE,
  pose_blob  BLOB NOT NULL
);

CREATE TABLE rep (
  rep_id         NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id     NUMBER NOT NULL REFERENCES training_session(session_id) ON DELETE CASCADE,
  rep_no         NUMBER NOT NULL,
  t_top          NUMBER,
  torso_dip      NUMBER,
  dip_knee       NUMBER,
  elbow_lockout  NUMBER,
  knee_lockout   NUMBER,
  arm_top        NUMBER,
  bar_foot       NUMBER,
  lean_top       NUMBER,
  forearm_rack   NUMBER,
  lumbar         NUMBER,
  lowering       NUMBER,
  peak_speed     NUMBER,
  avg_speed      NUMBER,
  speed_ratio    NUMBER,
  rule_score     NUMBER,
  ml_score       NUMBER,
  final_score    NUMBER,
  metrics_json   CLOB CHECK (metrics_json IS JSON),
  status_json    CLOB CHECK (status_json IS JSON),
  CONSTRAINT uq_rep UNIQUE (session_id, rep_no)
);

CREATE TABLE rep_label (
  label_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  rep_id      NUMBER NOT NULL REFERENCES rep(rep_id) ON DELETE CASCADE,
  labeler     VARCHAR2(64 CHAR) NOT NULL,
  coach_score NUMBER,
  flags_json  CLOB CHECK (flags_json IS JSON),
  created_at  TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT uq_rep_label UNIQUE (rep_id, labeler)
);
