import pandas as pd
import numpy as np
from numpy.linalg import pinv
from typing import Optional, Literal, Dict, Any, List
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

class OIPCalculator:
    """
    Optimal Investment Profile (OIP) Calculator.
    
    This class implements a proprietary algorithm to evaluate player value potential 
    based on Mahalanobis distance to an ideal profile, growth projection and 
    contract urgency.
    
    Formula: OIP = Growth * Urgency * Similarity
    """

    def __init__(self, t_window: int = 12):
        """
        Initialize the OIP Calculator.

        Args:
            t_window (int): Time window in months for urgency calculation. Default is 12.
        """
        self.scaler: Optional[StandardScaler] = None
        self.mu: Optional[np.ndarray] = None
        self.cov_inv: Optional[np.ndarray] = None
        self.feature_cols: Optional[List[str]] = None
        self.macro_position: Optional[str] = None
        self.t_window = t_window
        
        # Fallback features definition to ensure robustness if JSON is missing
        self._DEFAULT_FEATURES = {
            "Attacker": ["pace", "shooting", "dribbling", "attacking_finishing", "movement_reactions", "power_shot_power"],
            "Midfielder": ["passing", "dribbling", "skill_ball_control", "mentality_vision", "movement_agility", "power_stamina"],
            "Defender": ["defending", "physic", "defending_standing_tackle", "mentality_interceptions", "power_strength", "movement_sprint_speed"],
            "Goalkeeper": ["goalkeeping_diving", "goalkeeping_reflexes", "goalkeeping_handling", "goalkeeping_positioning"]
        }
        
        # Try to load from JSON, otherwise use defaults
        try:
            with open("../models_saved/selected_features_by_position.json", "r") as f:
                self.FEATURES_BY_MACRO_POS = json.load(f)
        except FileNotFoundError:
            self.FEATURES_BY_MACRO_POS = self._DEFAULT_FEATURES

    def clean_contract_dates(self, df: pd.DataFrame, initial_date: str) -> pd.DataFrame:
        """Preprocesses contract dates and calculates months to expiry."""
        df = df.copy()
        start = pd.to_datetime(initial_date, errors="coerce")
        
        if start is None:
            raise ValueError("Invalid initial_date format.")

        df["contract_expiration"] = pd.to_datetime(df["contract_expiration"], errors="coerce")
        # Remove rows without a valid contract expiration date
        df = df.dropna(subset=["contract_expiration"])
        
        # 1. Measure months to expiry
        df["months_to_expiry"] = (df["contract_expiration"] - start).dt.days / 30.44
        
        # 2. CORRECTION: Clamp negative values to 0.
        df.loc[df["months_to_expiry"] < 0, "months_to_expiry"] = 0
        
        return df.reset_index(drop=True)

    def fit_team_profile(self, df_team: pd.DataFrame) -> bool:
        """
        Fits the statistical profile (Mean & Covariance) based on a reference group.
        Includes regularization to prevent Singular Matrix errors.
        """
        df = df_team.copy()

        if self.macro_position:
            df = df[df["macro_position"] == self.macro_position]

        # Dynamic feature selection
        raw_features = self.FEATURES_BY_MACRO_POS.get(self.macro_position, [])
        valid_features = [c for c in raw_features if c in df.columns]

        if len(valid_features) < 2 or len(df) < 3:
            return False

        # Data Cleaning for Fitting
        df_num = df[valid_features].apply(pd.to_numeric, errors='coerce')
        
        # 1. Drop columns that are all NaN
        df_num = df_num.dropna(axis=1, how='all')
        # 2. Fill remaining NaNs with mean
        df_num = df_num.fillna(df_num.mean())
        # 3. Drop columns with 0 Variance (Constants break Mahalanobis)
        df_num = df_num.loc[:, df_num.std() > 0]
        
        self.feature_cols = df_num.columns.tolist()
        
        if len(self.feature_cols) < 2:
            return False

        # Scaling
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(df_num.values)

        # Statistics Calculation
        self.mu = X.mean(axis=0)
        
        # --- MATHEMATICAL FIX FOR STABILITY ---
        # We add a small "jitter" (regularization) to the diagonal.
        # This ensures the matrix is always invertible (SVD converges).
        cov = np.cov(X, rowvar=False)
        regularization = np.eye(cov.shape[0]) * 1e-6 
        self.cov_inv = pinv(cov + regularization)
        # --------------------------------------
        
        return True

    def _player_vector(self, row: pd.Series) -> np.ndarray:
        """Internal: Transforms a player row into the scaled vector space."""
        if not self.scaler or not self.feature_cols:
            raise RuntimeError("Model not fitted. Call fit_team_profile() first.")
            
        # Ensure we use exactly the same columns as in fit
        vals = pd.to_numeric(row[self.feature_cols], errors='coerce').fillna(0)
        
        # Log transform market value if it is used as a feature (optional logic)
        if "market_value" in self.feature_cols:
            vals = vals.copy()
            vals["market_value"] = np.log1p(vals["market_value"])

        return self.scaler.transform([vals.values])[0]

    def calculate_score(self, row: pd.Series) -> float:
        """
        Calculates the single OIP score based on the formula:
        OIP = Growth_Factor * Urgency * Similarity
        """
        try:
            # 1. Similarity (Mahalanobis)
            x = self._player_vector(row)
            diff = x - self.mu
            dist = np.sqrt(diff.T @ self.cov_inv @ diff)
            # d_norm = d_M / (1 + d_M)
            # similarity = 1 - d_norm = 1 / (1 + d_M)
            similarity = 1.0 / (1.0 + float(dist))

            # 2. Growth Factor (Logarithmic Potential)
            v_curr = float(row.get("market_value", 0))
            # We use predicted future value if available, otherwise current
            v_fut = float(row.get("future_market_value", v_curr))
            
            if v_curr <= 1000: return 0.0 # Filter anomalies
            
            growth = np.log1p(v_fut) - np.log1p(v_curr)
            if growth < 0: growth = 0.0 # Only reward positive potential

            # 3. Urgency (Contract Situation)
            # For free agents, months <= 0 implies Max Urgency (1.0)
            months = float(row.get("months_to_expiry", 0))
            urgency = max(0.0, 1.0 - (months / self.t_window))

            return growth * urgency * similarity * 100.0

        except Exception:
            return 0.0

    def calculate_oip_dataframe(self, df_players: pd.DataFrame) -> pd.DataFrame:
        """
        Applies OIP calculation to a full dataframe.
        Returns the original dataframe with an added 'oip' column.
        """
        if df_players.empty:
            return df_players.assign(oip=0.0)
            
        df_res = df_players.copy()
        
        # vectorized apply is safer here
        df_res['oip'] = df_res.apply(self.calculate_score, axis=1)
        
        return df_res.sort_values(by="oip", ascending=False).reset_index(drop=True)
    
    def calculate_oip_team(self, 
                           df: pd.DataFrame, 
                           team_id: float, 
                           initial_date: str, 
                           t_window: int = 12,
                           macro_position: Optional[str] = None,
                           min_value: Optional[float] = None,
                           max_value: Optional[float] = None,
                           min_age: Optional[int] = None,
                           max_age: Optional[int] = None,
                           league: Optional[str] = None,
                           nationality: Optional[str] = None) -> pd.DataFrame:
        """
        Orchestrates the full OIP analysis for a specific team context.

        Steps:
        1. Filters data by year (derived from initial_date).
        2. Preprocesses contract dates.
        3. Separates the specific 'Team' (reference) from the 'Candidates' (rest of market).
        4. Fits the ideal profile based on the Team's current players in that role.
        5. Calculates OIP scores for all candidates.

        Args:
            df (pd.DataFrame): Full player dataset.
            team_id (float): The club_team_id of the analyzing team.
            initial_date (str): Analysis date (e.g., "2022-01-01").
            t_window (int): Urgency window in months.
            macro_position (str): "Attacker", "Midfielder", "Defender", or "Goalkeeper".
            min_value, max_value (float): Market value filters.
            min_age, max_age (int): Age filters.
            league (str): Optional league filter for candidates.
            nationality (str): Optional nationality filter.

        Returns:
            pd.DataFrame: Ranked dataframe of candidates with OIP scores.
        """
        
        # Update instance parameters
        self.t_window = t_window
        self.macro_position = macro_position

        # 1. Filter by Year
        try:
            analysis_year = pd.to_datetime(initial_date).year
        except:
            raise ValueError("Invalid initial_date format.")
            
        df_year = df[df["year"] == analysis_year].copy()
        
        if df_year.empty:
            print(f"Warning: No data found for year {analysis_year}.")
            return pd.DataFrame()

        # 2. Clean Dates
        df_year = self.clean_contract_dates(df_year, initial_date)

        # 3. Split Team vs Candidates
        # Team Reference: Players currently in the club
        df_team = df_year[df_year["club_team_id"] == team_id].copy()
        
        # Candidates: Everyone else
        df_candidates = df_year[df_year["club_team_id"] != team_id].copy()

        # 4. Apply Candidate Filters
        if min_value is not None:
            df_candidates = df_candidates[df_candidates["market_value"] >= min_value]
        if max_value is not None:
            df_candidates = df_candidates[df_candidates["market_value"] <= max_value]
        if min_age is not None:
            df_candidates = df_candidates[df_candidates["player_age"] >= min_age]
        if max_age is not None:
            df_candidates = df_candidates[df_candidates["player_age"] <= max_age]
        if league is not None:
            df_candidates = df_candidates[df_candidates["league_name"] == league]
        if nationality is not None:
            df_candidates = df_candidates[df_candidates["nationality_name"] == nationality]
        
        # Filter by macro position (crucial for both fit and calc)
        if self.macro_position:
            df_team = df_team[df_team["macro_position"] == self.macro_position]
            df_candidates = df_candidates[df_candidates["macro_position"] == self.macro_position]

        if df_team.empty:
            print(f"Error: Team {team_id} has no players in position {self.macro_position} to build a profile.")
            return pd.DataFrame()

        # 5. Fit Profile
        if not self.fit_team_profile(df_team):
            print("Error: Could not fit statistical profile (insufficient data or variance).")
            return pd.DataFrame()

        # 6. Calculate Scores
        print(f"Analysing {len(df_candidates)} candidates for {self.macro_position} role...")
        results = self.calculate_oip_dataframe(df_candidates)
        
        return results