"""
Feature Engineering for FPL Breakout Prediction
Transforms raw player data into 50+ predictive features
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Creates predictive features from player data"""
    
    def __init__(self, players_df: pd.DataFrame, 
                 fbref_df: pd.DataFrame = None,
                 understat_df: pd.DataFrame = None):
        self.players = players_df.copy()
        self.fbref = fbref_df if fbref_df is not None else pd.DataFrame()
        self.understat = understat_df if understat_df is not None else pd.DataFrame()
        self.features = pd.DataFrame()
        
    def engineer_all_features(self) -> pd.DataFrame:
        """Master function to create all features"""
        logger.info("Engineering features...")
        
        # Start with basic player info
        features = self.players[[
            'player_id', 'web_name', 'position', 'team', 'price', 
            'ownership', 'ppg', 'minutes', 'games'
        ]].copy()
        
        # 1. Ownership & Value Features
        features = self._add_ownership_features(features)
        
        # 2. Form & Momentum Features
        features = self._add_form_features(features)
        
        # 3. Fixture Difficulty Features
        features = self._add_fixture_features(features)
        
        # 4. Price & Value Features
        features = self._add_value_features(features)
        
        # 5. Underlying Stats Features (if available)
        if not self.fbref.empty:
            features = self._add_underlying_stats_features(features)
        
        if not self.understat.empty:
            features = self._add_advanced_stats_features(features)
        
        # 6. World Cup Signal
        features = self._add_world_cup_features(features)
        
        # 7. Position-Specific Features
        features = self._add_position_features(features)
        
        # 8. Transfer Market Signals
        features = self._add_transfer_features(features)
        
        # 9. Percentile Features (normalized)
        features = self._add_percentile_features(features)
        
        # 10. Composite Features
        features = self._add_composite_features(features)
        
        # Handle NaN values
        features = features.fillna(0)
        
        self.features = features
        logger.info(f"Created {len(features.columns)} total features")
        
        return features
    
    def _add_ownership_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ownership-related features"""
        
        # Ownership tier
        df['ownership_bucket'] = pd.cut(
            df['ownership'], 
            bins=[0, 0.5, 1, 2, 3, 5, 100],
            labels=['ultra_low', 'very_low', 'low', 'low_mid', 'mid', 'high'],
            ordered=True
        )
        
        # Inverse ownership (opportunity signal)
        df['inverse_ownership'] = 100 - df['ownership']
        
        # Low ownership bonus (strong if <3%)
        df['low_ownership_signal'] = (df['ownership'] < 3.0).astype(int)
        
        return df
    
    def _add_form_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Form and recent performance features"""
        
        # Average PPG (how efficiently are they scoring)
        df['avg_ppg'] = df['total_points'] / df['games'].clip(lower=1)
        
        # PPG trend (current vs average)
        df['ppg_momentum'] = (df['ppg'] - df['avg_ppg']) / (df['avg_ppg'].clip(lower=0.5))
        
        # Games played (more data = more reliable)
        df['games_played_norm'] = df['games'] / 38  # Full season reference
        
        # Minutes per game
        df['minutes_per_game'] = df['minutes'] / df['games'].clip(lower=1)
        
        # Is getting more minutes recently (proxy for form)
        df['minutes_trend_signal'] = (df['minutes_per_game'] > 60).astype(int)
        
        return df
    
    def _add_fixture_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fixture difficulty for next 4 gameweeks"""
        
        # Already have fdr_next_4 from FPL API
        # Create additional fixture signals
        
        # Fixture friendly (lower FDR = easier)
        df['fixture_friendly'] = (df['fdr_next_4'] < 3.0).astype(int)
        
        # Very friendly
        df['fixture_very_friendly'] = (df['fdr_next_4'] < 2.5).astype(int)
        
        # Inverse FDR (for models)
        df['fdr_inverse'] = 4 - df['fdr_next_4']
        
        return df
    
    def _add_value_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Price and value for money features"""
        
        # Price tiers (budget focus)
        df['price_ultra_budget'] = (df['price'] <= 5.0).astype(int)
        df['price_budget'] = ((df['price'] > 5.0) & (df['price'] <= 6.5)).astype(int)
        
        # PPG per £m
        df['ppg_per_price'] = df['ppg'] / df['price'].clip(lower=0.1)
        
        # Total points per £m
        df['tpp_per_price'] = df['total_points'] / df['price'].clip(lower=0.1)
        
        # Value score (low price + reasonable points)
        df['value_score'] = (df['price_budget'] * 1.0 + 
                            (df['ppg'] > 2.0).astype(int) * 1.0 + 
                            (df['ppg_per_price'] > 0.5).astype(int) * 1.0)
        
        return df
    
    def _add_underlying_stats_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from underlying stats (XG, carries, defensive actions)"""
        
        # These would be merged from FBRef data
        # Placeholder structure - actual implementation merges with fbref_df
        
        stats_to_add = [
            'xg_90', 'xa_90', 'progressive_carries_90', 
            'progressive_passes_90', 'defensive_actions_90',
            'pass_completion_pct', 'tackles_90', 'blocks_90'
        ]
        
        for stat in stats_to_add:
            if stat not in df.columns:
                df[stat] = 0
        
        # Create ratios
        df['xg_to_ppg_ratio'] = df['xg_90'] / (df['ppg'].clip(lower=0.5) / 10)
        df['assists_progression'] = df['xa_90'] + df['progressive_passes_90']
        
        return df
    
    def _add_advanced_stats_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from Understat advanced metrics"""
        
        advanced_stats = [
            'xG90', 'xA90', 'shots_per_90', 'key_passes_per_90',
            'dribbles_per_90', 'pressures_per_90', 'pressure_success'
        ]
        
        for stat in advanced_stats:
            if stat not in df.columns:
                df[stat] = 0
        
        # Efficiency scores
        df['efficiency_attacking'] = df['xG90'] + df['xA90']
        df['efficiency_pressing'] = (df['pressures_per_90'] * 
                                     df['pressure_success'].clip(0, 100) / 100)
        
        return df
    
    def _add_world_cup_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """World Cup participation signal (decays over 10 weeks)"""
        
        # TODO: Load actual WC data from file/API
        # For MVP, we'll hardcode some known WC players
        
        wc_players = {
            # Would be populated from actual data
            # Format: 'Player Name': {'played': bool, 'minutes': int}
        }
        
        # World Cup played flag
        df['wc_played'] = df['web_name'].isin(wc_players.keys()).astype(int)
        
        # Weeks since start of season (for WC decay factor)
        # Assuming season starts in August, WC effect strongest weeks 1-4
        df['current_gameweek'] = np.ceil(df['minutes'] / (90 * 3)).clip(1, 38)
        
        # WC boost signal (100% for GW 1-4, linear decay to 0% by GW 10)
        df['wc_boost_factor'] = df.apply(self._calculate_wc_boost, axis=1)
        
        # If player had exceptional WC (would need performance ratings)
        df['wc_standout'] = 0  # Placeholder
        df['wc_standout_boost'] = df['wc_standout'] * df['wc_boost_factor']
        
        return df
    
    @staticmethod
    def _calculate_wc_boost(row):
        """Calculate World Cup freshness boost factor"""
        gw = row['current_gameweek']
        wc_played = row['wc_played']
        
        if not wc_played:
            return 0
        
        if gw <= 4:
            return 1.0  # Full boost first 4 gameweeks
        elif gw <= 10:
            # Linear decay from 1.0 to 0 between GW5 and GW10
            return max(0, 1.0 - (gw - 4) / 6)
        else:
            return 0
    
    def _add_position_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Position-specific features"""
        
        # Position encoding
        position_map = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
        df['pos_name'] = df['position'].map(position_map)
        
        # Position dummies
        for pos in ['GK', 'DEF', 'MID', 'FWD']:
            df[f'is_{pos}'] = (df['pos_name'] == pos).astype(int)
        
        # Expected PPG by position (rough estimates)
        position_expectations = {
            1: 2.0,   # GK
            2: 2.5,   # DEF
            3: 3.5,   # MID
            4: 3.0    # FWD
        }
        df['expected_ppg'] = df['position'].map(position_expectations)
        
        # Performance vs position expectation
        df['ppg_vs_expectation'] = df['ppg'] - df['expected_ppg']
        df['outperforming'] = (df['ppg'] > df['expected_ppg']).astype(int)
        
        return df
    
    def _add_transfer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transfer market signals"""
        
        # Transfer momentum (getting bought in/out)
        df['transfers_in_signal'] = (df['transfers_in'] > 0).astype(int)
        df['transfers_out_signal'] = (df['transfers_out'] > 0).astype(int)
        
        # Net transfers
        df['net_transfers'] = df['transfers_in'] - df['transfers_out']
        
        # Transfer % of owned
        df['transfer_in_rate'] = (
            df['transfers_in'] / (df['ownership'].clip(lower=0.1) + 1)
        ).clip(0, 5)
        
        return df
    
    def _add_percentile_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Percentile ranking features (normalized by position)"""
        
        # Get percentiles by position
        percentile_features = [
            'ppg', 'ppg_per_price', 'minutes_per_game', 
            'xg_90', 'xa_90', 'defensive_actions_90'
        ]
        
        for feature in percentile_features:
            if feature in df.columns:
                # Create percentile by position
                for pos in [1, 2, 3, 4]:
                    pos_mask = df['position'] == pos
                    if pos_mask.sum() > 0:
                        percentiles = df.loc[pos_mask, feature].rank(pct=True) * 100
                        df.loc[pos_mask, f'{feature}_percentile'] = percentiles
                    else:
                        df[f'{feature}_percentile'] = 0
        
        return df
    
    def _add_composite_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Composite features combining multiple signals"""
        
        # Breakout potential score (composite signal)
        # Based on: low ownership, good form, friendly fixtures, value
        df['breakout_potential_raw'] = (
            df['low_ownership_signal'] * 2.0 +           # Ultra low ownership
            df['ppg_momentum'].clip(0, 1) * 1.5 +         # Positive momentum
            df['fixture_friendly'] * 1.5 +                # Friendly fixtures
            df['outperforming'].astype(int) * 1.0 +       # Exceeding expectations
            df['value_score'] * 0.5 +                     # Value for money
            df['wc_boost_factor'] * 1.0 +                 # World Cup boost
            (df['minutes_per_game'] > 60).astype(int) * 1.0  # Regular starter
        )
        
        # Normalized breakout potential (0-100)
        max_potential = df['breakout_potential_raw'].quantile(0.95)
        df['breakout_potential_score'] = (
            (df['breakout_potential_raw'] / max_potential).clip(0, 1) * 100
        )
        
        # Risk score (high if: injuries, many competitions, low minutes)
        df['risk_score'] = (
            (df['minutes_per_game'] < 45).astype(int) * 2.0 +
            (df['ownership'] < 0.5).astype(int) * 1.0 +  # Very risky if near zero
            (df['ppg_momentum'] < -0.5).astype(int) * 1.5  # Negative form
        )
        
        # Adjusted potential (potential - risk)
        df['adjusted_breakout_score'] = (
            df['breakout_potential_score'] - (df['risk_score'] * 5).clip(0, 30)
        ).clip(0, 100)
        
        # Ceiling estimate (max realistic PPG in next 4 weeks)
        df['ppg_ceiling'] = (
            df['ppg'] + 
            (df['ppg_vs_expectation'] * 0.5).clip(-1, 2) +
            (df['fixture_very_friendly'] * 1.0)
        )
        
        return df
    
    def get_features_for_model(self) -> pd.DataFrame:
        """Return features formatted for ML model"""
        
        # Select numerical features for model
        feature_cols = [
            'ownership', 'inverse_ownership', 'low_ownership_signal',
            'ppg', 'avg_ppg', 'ppg_momentum', 'games_played_norm',
            'minutes_per_game', 'minutes_trend_signal',
            'fdr_next_4', 'fixture_friendly', 'fixture_very_friendly',
            'price', 'ppg_per_price', 'tpp_per_price', 'value_score',
            'xg_90', 'xa_90', 'progressive_carries_90', 'defensive_actions_90',
            'xG90', 'xA90', 'efficiency_attacking', 'efficiency_pressing',
            'wc_played', 'wc_boost_factor', 'wc_standout_boost',
            'is_GK', 'is_DEF', 'is_MID', 'is_FWD',
            'expected_ppg', 'ppg_vs_expectation', 'outperforming',
            'transfer_in_rate', 'net_transfers',
            'breakout_potential_raw', 'risk_score',
            'adjusted_breakout_score', 'ppg_ceiling'
        ]
        
        # Only keep features that exist
        available_features = [f for f in feature_cols if f in self.features.columns]
        
        return self.features[['player_id', 'web_name', 'position', 
                             'team', 'price', 'ownership'] + available_features]


if __name__ == "__main__":
    # Test feature engineering
    from data_collector import DataPipeline
    
    candidates, fpl_data, fbref, understat = DataPipeline.run_fresh_collection()
    
    engineer = FeatureEngineer(candidates, fbref, understat)
    features = engineer.engineer_all_features()
    
    print(f"Features shape: {features.shape}")
    print(features.head())
