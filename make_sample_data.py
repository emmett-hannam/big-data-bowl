"""
make_sample_data.py — generate small SYNTHETIC sample datasets so the apps/notebooks run
without the ~2.8 GB Big Data Bowl tracking data (which isn't committed; see README).

The values are RANDOM but follow the same schema, ranges, and per-play structure as the real
Big Data Bowl tables. They let `streamlit run streamlitapp.py` (and the model code) execute
end-to-end on placeholder data — not to produce meaningful football predictions.

Pure standard library (no numpy/pandas needed). Run:  python make_sample_data.py
Generates (at repo root, the paths the apps expect):
  - input_data_clean.csv
  - tracking_simplified_2023_all_weeks.csv
  - knn.csv
"""
import csv
import math
import random

random.seed(42)
N_GAMES, PLAYS_PER_GAME = 4, 12          # 48 plays total — small but enough to exercise the apps
FIELD_LEN, FIELD_WID = 120.0, 53.3       # NFL field dimensions (yards)

NAMES = [
    "Jared Goff", "Amon-Ra St. Brown", "Jahmyr Gibbs", "Sam LaPorta", "Jameson Williams",
    "David Montgomery", "Josh Reynolds", "Brock Wright", "Kalif Raymond", "Craig Reynolds",
    "Patrick Mahomes", "Travis Kelce", "Isiah Pacheco", "Rashee Rice", "Marquez Valdes-Scantling",
    "CeeDee Lamb", "Dak Prescott", "Tony Pollard", "Jake Ferguson", "Brandin Cooks",
]
OFF_POS = ["WR", "WR", "WR", "TE", "RB"]
DEF_POS = ["CB", "CB", "S", "S", "LB", "LB", "DE", "DE", "DT", "DT", "NB"]

CLEAN_COLS = ["game_id", "play_id", "player_to_predict", "nfl_id", "frame_id", "player_side",
              "player_role", "ball_land_x", "ball_land_y", "o_clean", "dir_clean", "x_clean",
              "y_clean", "s_clean", "a_clean", "dir_radians", "v_x", "v_y", "prev_x", "prev_y"]
TRACK_COLS = ["game_id", "play_id", "nfl_id", "player_name", "position", "player_side", "is_target",
              "x_start", "y_start", "x_mid", "y_mid", "s_mid", "dir_mid", "o_mid",
              "dx_start_mid", "dy_start_mid", "dx_mid_end", "dy_mid_end"]
KNN_COLS = ["game_id", "play_id", "player_name", "player_role", "distance_qb_wr", "orientation_diff",
            "wr_speed", "wr_accel", "down", "yards_to_go", "yardline_number", "defenders_in_the_box",
            "dropback_distance", "pass_completed"]


def build():
    clean, track, knn = [], [], []
    for g in range(N_GAMES):
        game_id = int(f"20230907{g:02d}")
        for p in range(PLAYS_PER_GAME):
            play_id = 100 + p * 7
            ball_x = round(random.uniform(20, FIELD_LEN - 20), 2)
            ball_y = round(random.uniform(5, FIELD_WID - 5), 2)
            n_off, n_def = 6, 6
            target_idx = random.randint(1, n_off - 1)        # one targeted receiver (never the QB at 0)

            for i in range(n_off):
                nfl_id = random.randint(30000, 60000)
                name = random.choice(NAMES)
                is_qb = (i == 0)
                pos = "QB" if is_qb else OFF_POS[(i - 1) % len(OFF_POS)]
                xs, ys = round(random.uniform(10, FIELD_LEN - 10), 2), round(random.uniform(2, FIELD_WID - 2), 2)
                dx1, dy1 = round(random.gauss(0, 1.5), 2), round(random.gauss(0, 1.0), 2)
                dx2, dy2 = round(random.gauss(0, 1.5), 2), round(random.gauss(0, 1.0), 2)
                x_mid, y_mid = round(xs + dx1, 2), round(ys + dy1, 2)
                s = round(random.uniform(0, 9), 2)
                a = round(random.uniform(0, 8), 2)
                o = round(random.uniform(0, 360), 2)
                d = round(random.uniform(0, 360), 2)
                is_target = int((not is_qb) and i == target_idx)
                role = ("Passer" if is_qb else
                        "Targeted Receiver" if is_target else "Other Route Runner")

                clean.append([game_id, play_id, bool(is_target), nfl_id, random.randint(20, 60),
                              "Offense", role, ball_x, ball_y, o, d, x_mid, y_mid, s, a,
                              round(math.radians(d), 4), round(s * math.cos(math.radians(d)), 4),
                              round(s * math.sin(math.radians(d)), 4), round(x_mid - dx2, 2),
                              round(y_mid - dy2, 2)])
                track.append([game_id, play_id, nfl_id, name, pos, "Offense", is_target,
                              xs, ys, x_mid, y_mid, s, d, o, dx1, dy1, dx2, dy2])
                if not is_qb:
                    knn.append([game_id, play_id, name, role, round(random.uniform(2, 40), 2),
                                round(random.uniform(0, 180), 2), s, a, random.randint(1, 4),
                                random.randint(1, 19), random.randint(1, 49), random.randint(4, 7),
                                round(random.uniform(3, 10), 2), random.randint(0, 1)])

            for j in range(n_def):
                nfl_id = random.randint(30000, 60000)
                xs, ys = round(random.uniform(10, FIELD_LEN - 10), 2), round(random.uniform(2, FIELD_WID - 2), 2)
                track.append([game_id, play_id, nfl_id, random.choice(NAMES), DEF_POS[j % len(DEF_POS)],
                              "Defense", 0, xs, ys, round(xs + random.gauss(0, 1.5), 2),
                              round(ys + random.gauss(0, 1), 2), round(random.uniform(0, 9), 2),
                              round(random.uniform(0, 360), 2), round(random.uniform(0, 360), 2),
                              round(random.gauss(0, 1.5), 2), round(random.gauss(0, 1), 2),
                              round(random.gauss(0, 1.5), 2), round(random.gauss(0, 1), 2)])

    _write("input_data_clean.csv", CLEAN_COLS, clean)
    _write("tracking_simplified_2023_all_weeks.csv", TRACK_COLS, track)
    _write("knn.csv", KNN_COLS, knn)
    print(f"Wrote {len(clean)} clean rows, {len(track)} tracking rows, {len(knn)} knn rows "
          f"across {N_GAMES * PLAYS_PER_GAME} synthetic plays.")


def _write(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


if __name__ == "__main__":
    build()
