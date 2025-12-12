import pandas as pd
import numpy as np

# -------------------------------
# CONFIG
# -------------------------------
TRACKING_CSV = "tracking_simplified_2023_all_weeks.csv"
SUPP_CSV = "supplementary_minimal.csv"
OUTPUT_CSV = "training_features_w01.csv"

QB_POSITION_NAME = "QB"
FACING_ANGLE_THRESHOLD_DEG = 45


# -------------------------------
# HELPERS
# -------------------------------
def euclidean(x1, y1, x2, y2):
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)


def angle_between(v1, v2):
    dot = np.dot(v1, v2)
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm == 0:
        return np.nan
    cos_theta = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv(TRACKING_CSV)
supp = pd.read_csv(SUPP_CSV)

# -------------------------------
# SPLIT ROLES
# -------------------------------
offense = df[df["player_side"] == "Offense"].copy()
defense = df[df["player_side"] == "Defense"].copy()

# -------------------------------
# QB MID-FRAME PER PLAY
# -------------------------------
qbs = offense[offense["position"] == QB_POSITION_NAME][
    ["game_id", "play_id", "x_mid", "y_mid", "dir_mid"]
].rename(columns={
    "x_mid": "qb_x",
    "y_mid": "qb_y",
    "dir_mid": "qb_dir"
})

offense = offense.merge(
    qbs,
    on=["game_id", "play_id"],
    how="left"
)
##

defense_by_play = {
    (gid, pid): g[["x_mid", "y_mid"]].values
    for (gid, pid), g in defense.groupby(["game_id", "play_id"])
}

DEFENDER_RADIUS = 2.0  # yards

def count_defenders_within_radius(row):
    key = (row.game_id, row.play_id)
    if key not in defense_by_play:
        return 0

    defenders = defense_by_play[key]
    dx = defenders[:, 0] - row.x_mid
    dy = defenders[:, 1] - row.y_mid
    d = np.sqrt(dx**2 + dy**2)

    return int((d <= DEFENDER_RADIUS).sum())

offense["num_defenders_within_2yd"] = offense.apply(
    count_defenders_within_radius, axis=1
)


# -------------------------------
# FEATURE: Receiver velocity projected away from QB
# vel_proj_away_qb > 0  => moving away from QB
# vel_proj_away_qb ~ 0  => lateral
# vel_proj_away_qb < 0  => moving back toward QB
# -------------------------------

# QB -> receiver vector
dx_qr = offense["x_mid"] - offense["qb_x"]
dy_qr = offense["y_mid"] - offense["qb_y"]
dist_qr = np.sqrt(dx_qr**2 + dy_qr**2)

# Unit vector from QB to receiver (avoid divide-by-zero)
ux = np.where(dist_qr > 0, dx_qr / dist_qr, 0.0)
uy = np.where(dist_qr > 0, dy_qr / dist_qr, 0.0)

# Receiver velocity vector from speed + direction
# NOTE: dir_mid is in degrees in the tracking data
theta = np.radians(offense["dir_mid"])
vx = offense["s_mid"] * np.cos(theta)
vy = offense["s_mid"] * np.sin(theta)

# Projection of receiver velocity onto QB->receiver direction
offense["vel_proj_away_qb"] = (vx * ux) + (vy * uy)

# Split velocity projection into magnitude + direction
offense["abs_vel_proj"] = offense["vel_proj_away_qb"].abs()
offense["vel_toward_qb"] = (offense["vel_proj_away_qb"] < 0).astype(int)

print("vel_proj_away_qb exists:", "vel_proj_away_qb" in offense.columns)

# -------------------------------
# FEATURE 1: DISTANCE TO QB
# -------------------------------
offense["dist_to_qb"] = euclidean(
    offense["x_mid"], offense["y_mid"],
    offense["qb_x"], offense["qb_y"]
)

# -------------------------------
# FEATURE 2: NEAREST DEFENDER
# -------------------------------
def nearest_defender_info(row):
    same_play = defense[
        (defense.game_id == row.game_id) &
        (defense.play_id == row.play_id)
    ]
    if same_play.empty:
        return pd.Series({"nearest_defender_dist": np.nan,
                          "nearest_def_x": np.nan,
                          "nearest_def_y": np.nan})

    dx = same_play.x_mid.values - row.x_mid
    dy = same_play.y_mid.values - row.y_mid
    d = np.sqrt(dx**2 + dy**2)
    i = int(np.argmin(d))

    return pd.Series({
        "nearest_defender_dist": float(d[i]),
        "nearest_def_x": float(same_play.x_mid.values[i]),
        "nearest_def_y": float(same_play.y_mid.values[i]),
    })

offense[["nearest_defender_dist", "nearest_def_x", "nearest_def_y"]] = offense.apply(
    nearest_defender_info, axis=1
)


LANE_PERP_THRESHOLD = 1.5  # yards (tune later)

def lane_features(row):
    # Need QB + receiver + nearest defender coordinates
    if pd.isna(row.qb_x) or pd.isna(row.nearest_def_x):
        return pd.Series({
            "lane_def_between": 0,
            "lane_def_perp_dist": np.nan,
            "lane_def_proj_frac": np.nan,
        })

    # QB -> receiver vector
    vx = row.x_mid - row.qb_x
    vy = row.y_mid - row.qb_y
    v2 = vx*vx + vy*vy
    if v2 == 0:
        return pd.Series({
            "lane_def_between": 0,
            "lane_def_perp_dist": np.nan,
            "lane_def_proj_frac": np.nan,
        })

    # QB -> defender vector
    wx = row.nearest_def_x - row.qb_x
    wy = row.nearest_def_y - row.qb_y

    # Projection fraction t along QB->receiver segment
    t = (wx*vx + wy*vy) / v2  # 0 = at QB, 1 = at receiver
    t_clamped = max(0.0, min(1.0, float(t)))

    # Closest point on segment
    cx = row.qb_x + t_clamped * vx
    cy = row.qb_y + t_clamped * vy

    # Perpendicular distance from defender to segment
    perp = float(np.sqrt((row.nearest_def_x - cx)**2 + (row.nearest_def_y - cy)**2))

    # Between if projection lies within segment and defender is close to lane
    between = int((t >= 0.0) and (t <= 1.0) and (perp <= LANE_PERP_THRESHOLD))

    return pd.Series({
        "lane_def_between": between,
        "lane_def_perp_dist": perp,
        "lane_def_proj_frac": float(t),
    })

offense[["lane_def_between", "lane_def_perp_dist", "lane_def_proj_frac"]] = offense.apply(
    lane_features, axis=1
)


# -------------------------------
# FEATURE 3: QB FACING RECEIVER
# -------------------------------
def qb_facing_receiver(row):
    if pd.isna(row.qb_dir):
        return 0

    qb_angle = np.radians(row.qb_dir)
    qb_vec = np.array([np.cos(qb_angle), np.sin(qb_angle)])

    rec_vec = np.array([
        row.x_mid - row.qb_x,
        row.y_mid - row.qb_y
    ])

    angle = angle_between(qb_vec, rec_vec)
    return int(angle <= FACING_ANGLE_THRESHOLD_DEG)


offense["qb_facing_receiver"] = offense.apply(
    qb_facing_receiver,
    axis=1
)

# -------------------------------
# MERGE SUPPLEMENTARY DATA
# -------------------------------
offense = offense.merge(
    supp,
    on=["game_id", "play_id"],
    how="left"
)

offense["position_norm"] = offense["position"].astype(str).str.strip().str.upper()
offense = offense[offense["position_norm"] != "QB"].copy()

# -------------------------------
# FINAL TRAINING TABLE
# -------------------------------
KEEP_COLS = [
    # identifiers
    "game_id",
    "play_id",
    "nfl_id",
    "player_name",
    "position",

    # label
    "is_target",

    # QB-relative / defender features
    "dist_to_qb",
    "nearest_defender_dist",
    "qb_facing_receiver",
    "vel_proj_away_qb",

    # supplementary context
    "down",
    "yards_to_go",
    "yardline_side",
    "yardline_number",
    "possession_team",

    #"lane_def_between",
    #"lane_def_perp_dist",

    "abs_vel_proj",
    "vel_toward_qb",
    "num_defenders_within_2yd",

]

training_df = offense[KEEP_COLS].copy()

# Round numeric columns
num_cols = training_df.select_dtypes(include="number").columns
training_df[num_cols] = training_df[num_cols].round(3)

# Save
training_df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved training file: {OUTPUT_CSV}")

