import pandas as pd

supp = pd.read_csv("supplementary_data.csv")

KEEP_SUPP_COLS = [
    "game_id",
    "play_id",
    "down",
    "yards_to_go",
    "yardline_side",
    "yardline_number",
    "possession_team",
    "route_of_targeted_receiver",
    
]

supp_minimal = (
    supp[KEEP_SUPP_COLS]
    .drop_duplicates()
)

supp_minimal.to_csv(
    "supplementary_minimal.csv",
    index=False
)

print("Saved: supplementary_minimal.csv")
