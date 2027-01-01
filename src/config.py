"""Project-wide configuration grounded in Vink et al. (Scientific Data, 2019)."""

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
STAGE1_REPORTS_DIR = REPORTS_DIR / "stage1"
STAGE2_REPORTS_DIR = REPORTS_DIR / "stage2"
STAGE3_REPORTS_DIR = REPORTS_DIR / "stage3"
STAGE4_REPORTS_DIR = REPORTS_DIR / "stage4"
STAGE5_REPORTS_DIR = REPORTS_DIR / "stage5"
STAGE6_REPORTS_DIR = REPORTS_DIR / "stage6"
STAGE7_REPORTS_DIR = REPORTS_DIR / "stage7"
STAGE8_REPORTS_DIR = REPORTS_DIR / "stage8"
SPLITS_DIR = PROCESSED_DIR / "splits"
LOCKED_TEST_DIR = SPLITS_DIR / "locked_test"
MODELS_DIR = PROJECT_ROOT / "models"

# Raw source filenames (from Figshare DOI 10.6084/m9.figshare.c.4176698)
RAW_SUMMARIZED_FILE = RAW_DIR / "4 Summarized_data_per_second.csv"
RAW_IRRADIANCE_FILE = RAW_DIR / "3 Raw hourly data solar irradiation yyyymmdd.csv"
RAW_PRICES_FILE = RAW_DIR / "5 Electricity prices.csv"
RAW_HOLIDAYS_FILE = RAW_DIR / "6 Holidays.csv"

# Processed outputs
STAGE1_CLEAN_CSV = PROCESSED_DIR / "stage1_hourly_clean.csv"
STAGE1_AUDIT_JSON = STAGE1_REPORTS_DIR / "stage1_audit.json"
STAGE1_GAP_LOG_CSV = STAGE1_REPORTS_DIR / "stage1_gap_log.csv"
STAGE1_PLOT_PNG = STAGE1_REPORTS_DIR / "stage1_diagnostics.png"

STAGE2_LABELS_CSV = PROCESSED_DIR / "stage2_hourly_labels.csv"
STAGE2_AUDIT_JSON = STAGE2_REPORTS_DIR / "stage2_audit.json"
STAGE2_PLOT_PNG = STAGE2_REPORTS_DIR / "stage2_diagnostics.png"

STAGE3_FEATURES_CSV = PROCESSED_DIR / "stage3_features.csv"
STAGE3_FEATURE_META_JSON = STAGE3_REPORTS_DIR / "stage3_audit.json"

STAGE4_AUDIT_JSON = STAGE4_REPORTS_DIR / "stage4_audit.json"
STAGE4_TEST_LOCK_JSON = STAGE4_REPORTS_DIR / "test_lock.json"
STAGE4_PLOT_PNG = STAGE4_REPORTS_DIR / "stage4_split_timeline.png"
SCALER_PATH = SPLITS_DIR / "scaler_train_only.joblib"

STAGE5_COST_WEIGHTS_CSV = PROCESSED_DIR / "stage5_train_cost_weights.csv"
STAGE5_COST_WEIGHTS_AUDIT_JSON = STAGE5_REPORTS_DIR / "cost_weights_audit.json"
STAGE5_RESULTS_JSON = STAGE5_REPORTS_DIR / "stage5_val_results.json"
STAGE5_RESULTS_CSV = STAGE5_REPORTS_DIR / "stage5_val_metrics.csv"
STAGE5_PLOT_PNG = STAGE5_REPORTS_DIR / "stage5_diagnostics.png"
STAGE5_MODELS_DIR = MODELS_DIR / "stage5"

STAGE6_EXPERIMENTS_CSV = STAGE6_REPORTS_DIR / "stage6_experiments.csv"
STAGE6_AUDIT_JSON = STAGE6_REPORTS_DIR / "stage6_audit.json"
STAGE6_FROZEN_CONFIG_JSON = STAGE6_REPORTS_DIR / "frozen_config.json"
STAGE6_OPTUNA_TRIALS_CSV = STAGE6_REPORTS_DIR / "optuna_trials.csv"
STAGE6_PLOT_PNG = STAGE6_REPORTS_DIR / "stage6_experiments.png"

STAGE7_RESULTS_JSON = STAGE7_REPORTS_DIR / "stage7_final_results.json"
STAGE7_RESULTS_CSV = STAGE7_REPORTS_DIR / "stage7_final_metrics.csv"
STAGE7_TEST_PREDS_CSV = STAGE7_REPORTS_DIR / "stage7_test_predictions.csv"
STAGE7_TRAINVAL_WEIGHTS_CSV = PROCESSED_DIR / "stage7_trainval_cost_weights.csv"
STAGE7_PLOT_PNG = STAGE7_REPORTS_DIR / "stage7_final_test.png"
FINAL_MODELS_DIR = MODELS_DIR / "final"

# Cost weight clipping bounds (applied strictly on training data)
COST_WEIGHT_CLIP_LOW_Q = 0.05
COST_WEIGHT_CLIP_HIGH_Q = 0.95
COST_WEIGHT_MIN_FLOOR = 0.10  # yen/kWh floor so zero-regret hours still keep small positive weight

# Stage 3 feature parameters (strictly information known BEFORE hour t starts)
FEATURE_LAGS_HOURS = [1, 2, 3, 24, 168]
FEATURE_ROLL_WINDOWS_HOURS = [3, 24, 168]
TARIFF_TIER_TO_ID = {
    "nighttime": 0,
    "daytime": 1,
    "summer_daytime": 2,
    "summer_peaktime": 3,
}

# Stage 2 rolling LP parameters
LP_HORIZON_HOURS = 48
LP_APPLY_HOURS = 24
BATTERY_WEAR_COST_YEN_KWH = 0.50   # small wear cost per kWh charged or discharged (¥/kWh)
LP_TIE_BREAK_EPS_YEN_KWH = 1e-4    # deterministic tie-break: charge late, discharge early
LP_CURTAIL_EPS_YEN_KWH = 1e-5      # prevent gratuitous solar curtailment
ACTION_HOLD_DEADBAND_KW = 1.0      # |P_batt| < 1.0 kW -> HOLD

# Canonical action encoding
ACTION_NAMES = ["CHARGE", "HOLD", "DISCHARGE"]
ACTION_TO_ID = {"CHARGE": 0, "HOLD": 1, "DISCHARGE": 2}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}

# Missing value sentinel specified in dataset / prompt
MISSING_SENTINEL = -999999
MAX_INTERP_GAP_HOURS = 2

# Dataset machine codes -> semantic column names
MACHINE_CODE_MAP = {
    "10101": "battery_kw",          # Active power of battery (kW; +discharge, -charge, verified in Stage 1)
    "10105": "battery_voltage_v",   # Direct voltage of battery (V)
    "10106": "battery_current_a",   # Direct current of battery (A)
    "10201": "grid_voltage_v",      # Voltage at receiving end (V)
    "10203": "grid_purchase_kw",    # Active power of purchased electricity (kW)
    "10307": "solar_kw",            # Total active power generation by all 4 solar arrays (kW)
    "12144": "battery_cmd_kw",      # Active battery power command value (kW)
    "12152": "battery_soc_pct_raw", # State of charge of battery (%)
    "20106": "solar_array1_kw",
    "20109": "solar_array2_kw",
    "20112": "solar_array3_kw",
    "20115": "solar_array4_kw",
}

# Physical battery specifications (from prompt & Vink et al. 2019)
BATTERY_CAPACITY_KWH = 326.0
BATTERY_MAX_POWER_KW = 90.0
BATTERY_SOC_MIN_PCT = 30.0
BATTERY_SOC_MAX_PCT = 95.0
BATTERY_SOC_MIN_FRAC = BATTERY_SOC_MIN_PCT / 100.0
BATTERY_SOC_MAX_FRAC = BATTERY_SOC_MAX_PCT / 100.0
BATTERY_EFF_ONE_WAY = 0.95  # 95% charge eff, 95% discharge eff

# Exact TOU tariff rules from Vink et al. (2019), Scientific Data 6:190020 (PMC6383063):
# - Overriding rule: Sundays, national holidays (6 Holidays.csv), AND these 7 extra dates
#   use Nighttime price all day: Jan 2, Jan 3, Apr 30, May 1, May 2, Dec 30, Dec 31.
# - Summer (Jul 1 - Sep 30):
#     08:00-13:00 and 16:00-22:00 -> Summer daytime
#     13:00-16:00                 -> Summer peaktime
#     22:00-08:00                 -> Nighttime
# - Non-summer (Oct 1 - Jun 30):
#     08:00-22:00                 -> Daytime
#     22:00-08:00                 -> Nighttime
# - FIT surcharge is always in effect during 2015-2018 (solar surcharge ended Sep 2014).
EXTRA_LOW_PRICE_MONTH_DAYS = {
    (1, 2),
    (1, 3),
    (4, 30),
    (5, 1),
    (5, 2),
    (12, 30),
    (12, 31),
}
SUMMER_MONTHS = {7, 8, 9}
DAYTIME_HOURS = set(range(8, 22))       # 08:00 to 21:59 (hour 8..21)
SUMMER_PEAK_HOURS = {13, 14, 15}        # 13:00 to 15:59 (hour 13..15)

# Chronological split boundaries (Stage 4)
TRAIN_START = "2015-01-01 00:00:00"
TRAIN_END = "2016-04-30 23:00:00"
VAL_START = "2016-05-01 00:00:00"
VAL_END = "2017-04-30 23:00:00"
TEST_START = "2017-05-01 00:00:00"
TEST_END = "2018-04-30 23:00:00"
