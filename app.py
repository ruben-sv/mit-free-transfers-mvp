import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import requests
import base64
from PIL import Image
from io import BytesIO
from numpy.linalg import norm
from model import OIPCalculator

############################################################################################################################################################
###                                                                  CONFIG & DATA LOAD                                                                  ###
############################################################################################################################################################
st.set_page_config(page_title="OIP Model", layout="wide")

# 1. LOAD RAW CSV (For the UI Dropdowns as per your code)
@st.cache_data
def load_raw_csv():
    df = pd.read_csv("./data/player_last_version.csv")
    return df

data = load_raw_csv()

############################################################################################################################################################
###                                                                BACKEND LOGIC                                                                         ###
############################################################################################################################################################

import base64

oipCal = OIPCalculator()


############################################################################################################################################################
###                                                                     FRONTEND                                                                         ###
############################################################################################################################################################

# --- HEADER ---
st.markdown("---")
st.markdown("<h2 style='text-align: center;'>\n\nWelcome to the OIP Model, find the ideal free transfer option for any club</h2>", unsafe_allow_html=True)

# --- PREPARE DATA FOR UI ---
data["display_name"] = data["club_name"] + " (From " + data["year"].astype(str) + ")"

# Sorting logic
data = data.sort_values(
    by=["year", "overall"], 
    ascending=[False, False]
)

clubs = list(data["display_name"].unique())
options = [None] + clubs

# --- PLAYER SELECTION ---
col_left, col_mid, col_right = st.columns([2, 3, 2])
with col_mid:
    selected_club = st.selectbox(
        "Select a club:",
        options,
        index=0,
        format_func=lambda x: "" if x is None else x,
        key="club_select"
    )

    club_info = None # Initialize variable

    if selected_club is None:
        st.write("No club have been selected yet.")
    else:
        # Get the row from the CSV dataframe
        club_info = data.loc[data["display_name"] == selected_club].iloc[0]
        final_year = club_info["year"]
        st.write(f"You have selected: **{club_info['display_name']}**")
        
        # Center the face
        col_img_left, col_img_mid, col_img_right = st.columns([2, 2, 1])
        with col_img_mid:
            url = club_info.get("club_logo_url")
            
            try:
                # 1. Define a 'User-Agent' to look like a real browser
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                }
                
                # 2. Download the image using requests + headers
                if url and isinstance(url, str) and url.startswith("http"):
                    response = requests.get(url, headers=headers, timeout=2)
                    
                    # 3. Convert the bytes to an image and show it
                    if response.status_code == 200:
                        img = Image.open(BytesIO(response.content))
                        st.image(img, width=120)
                    else:
                        st.image("https://cdn.sofifa.net/player_0.svg", width=120)
                else:
                    st.image("https://cdn.sofifa.net/player_0.svg", width=120)

            except Exception as e:
                # Fallback image
                st.image("https://cdn.sofifa.net/player_0.svg", width=120)


st.markdown("---")

# --- FILTERS ---
st.markdown("<h3 style='text-align: center;'>\nSelect filters:</h3>", unsafe_allow_html=True)

# Create sorted list of unique nationalities, removing NaNs
unique_nationalities = sorted(list(data["nationality_name"].dropna().unique()))
nationality_options = ["Any"] + unique_nationalities

# Create sorted list of unique positions, removing NaNs
unique_macro_positions = sorted(list(data["macro_position"].dropna().unique()))
macro_positions = ["Any"] + unique_macro_positions

# Create list of ages from 16 to 36
age_options = ["Any"] + list(range(16, 41))

# Create 3 columns
c1, c6, c2, c3, c4, c5 = st.columns(6)

with c1:
    # Age Filter
    selected_age = st.selectbox("Minimum age of the players:", age_options, index=0) 
with c2:
    # Nationality Filter (renamed variable for clarity)
    selected_nationality = st.selectbox("Nationality of the players:", nationality_options, index=0)
with c3:
    # Position Filter (renamed variable for clarity)
    selected_position = st.selectbox("Macro position of the players:", macro_positions, index=0)
with c5:
    # Transfer budget range
    market_value = st.slider(
        "Minimum market Value (€)",
        min_value=0,
        max_value=100_000_000,
        value=500_000,
        step=500_000
    )
with c4:
    # Number of results
    window_considered = st.slider("Transfer window considered:",min_value=6,
        max_value=24,
        value=18,
        step=6)
with c6:
    # Age Filter
    selected_max_age = st.selectbox("Maximum age of the players:", age_options, index=0) 


# Process Filter Values
final_age = None if selected_age == "Any" else selected_age
final_max_age = None if selected_max_age == "Any" else selected_max_age
final_nationality = None if selected_nationality == "Any" else selected_nationality
final_position =  None if selected_position == "Any" else selected_position

############################################################################################################################################################
###                                                               RUN ALGORITHM                                                                          ###
############################################################################################################################################################

st.markdown("<br>", unsafe_allow_html=True)
col_btn_1, col_btn_2, col_btn_3 = st.columns([1, 2, 1])

with col_btn_2:
    # Only show button if a club is selected
    if selected_club is not None:
        run_btn = st.button("🚀 Calculate Ideal Free Transfer Option", type="primary", use_container_width=True)
    else:
        run_btn = False

if run_btn and club_info is not None:
    # Extract IDs from the selected row
    target_id = club_info["club_team_id"]
    final_date = str(final_year) + "-01-01"
            
    if final_position is not None:
        with st.spinner(f"Analyzing {club_info['club_name']} statistics..."):
        
            result = oipCal.calculate_oip_team(df=data, team_id= target_id, initial_date= final_date, min_age = final_age, max_age=final_max_age, nationality = final_nationality,  t_window=window_considered, macro_position=final_position, min_value=market_value)  
            result = result[result["oip"] > 0].head(10)

            if result is not None and not result.empty:
                st.markdown("---")
                
                # 1. SHOW TABLE
                st.subheader(f"Top {len(result)} most OIP Players to {club_info['club_name']} from {final_year}")
                
                columns_to_show = [
                    "short_name",
                    "player_age",
                    "nationality_name",
                    "market_value",
                    "contract_expiration",
                    "oip"
                ]
                result_view = result[columns_to_show]

                column_rename_map = {
                    "short_name": "Player",
                    "player_age": "Age",
                    "nationality_name": "Nationality",
                    "market_value": "Market Value (€)",
                    "contract_expiration": "Contract Expiration",
                    "oip": "OIP Score"
                }

                result_view = result_view.rename(columns=column_rename_map)
                
                result_view["Contract Expiration"] = (
                    pd.to_datetime(result_view["Contract Expiration"])
                    .dt.strftime("%Y-%m-%d")
                )

                st.dataframe(
                    result_view.style
                        .format({
                            "Market Value (€)": "€{:,.0f}",
                            "OIP Score": "{:.2f}"
                        }),
                    use_container_width=True
                )
                
            else:
                st.warning(f"No players found with the selected filters (Age: {selected_age}, Maximum Age: {selected_max_age}, Nationality: {selected_nationality}). Try relaxing the filters.")
    else:
        st.error("Error: No macro position was selected.")