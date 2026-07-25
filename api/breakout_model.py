"""
Breakout Prediction Model
XGBoost model trained to predict player breakouts with SHAP explanations
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
import logging
from datetime import datetime
from typing import Tuple, Dict, List

logger = logging.getLogger(__name__)

class BreakoutModel:
    """ML model for predicting player breakouts"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.explainer = None
        self.shap_values = None
        
    def train_model(self, features_df: pd.DataFrame, 
                   historical_labels: pd.Series = None) -> None:
        """
        Train XGBoost model on historical data
        
        If no historical labels provided, creates synthetic training data
        based on heuristic breakout patterns
        """
        
        logger.info("Training XGBoost model...")
        
        # Select feature columns (exclude identifiers)
        exclude_cols = {'player_id', 'web_name', 'position', 'team', 'price', 'ownership'}
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        X = features_df[feature_cols].fillna(0)
        self.feature_columns = feature_cols
        
        # If no labels provided, create synthetic labels based on composite score
        if historical_labels is None:
            # Use adjusted_breakout_score as proxy for label
            # In production, would use actual historical data of who broke out
            threshold = features_df['adjusted_breakout_score'].quantile(0.70)
            y = (features_df['adjusted_breakout_score'] > threshold).astype(int)
        else:
            y = historical_labels
        
        logger.info(f"Breakout class distribution: {y.value_counts().to_dict()}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train XGBoost with class weighting for imbalance
        class_weight = y.value_counts()[0] / y.value_counts()[1] if len(y.value_counts()) > 1 else 1.0
        
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_weight,
            random_state=42,
            verbosity=0,
            eval_metric='logloss'
        )
        
        self.model.fit(X_scaled, y)
        
        logger.info("Model training complete")
        
        # Initialize SHAP explainer
        self.explainer = shap.TreeExplainer(self.model)
        self.shap_values = self.explainer.shap_values(X_scaled)
        
    def predict_breakouts(self, features_df: pd.DataFrame, 
                         top_n: int = 50) -> pd.DataFrame:
        """
        Predict breakout probability for all players
        Returns top N candidates with explanations
        """
        
        logger.info("Generating predictions...")
        
        # Prepare features
        X = features_df[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)
        
        # Get probability predictions (class 1 = breakout)
        predictions = self.model.predict_proba(X_scaled)
        breakout_prob = predictions[:, 1] * 100  # Convert to percentage
        
        # Create results dataframe
        results = features_df[['player_id', 'web_name', 'position', 'team', 
                              'price', 'ownership']].copy()
        results['breakout_probability'] = breakout_prob
        results['breakout_probability_raw'] = breakout_prob
        
        # Add model decision
        results['predicted_breakout'] = (breakout_prob > 50).astype(int)
        
        # Calculate SHAP feature importance per player
        results = self._add_shap_explanations(results, X_scaled, features_df)
        
        # Sort by probability and get top N
        top_results = results.nlargest(top_n, 'breakout_probability')
        
        logger.info(f"Generated predictions for {len(results)} players")
        logger.info(f"Top breakout candidates: {top_results['web_name'].head(10).tolist()}")
        
        return top_results
    
    def _add_shap_explanations(self, results_df: pd.DataFrame, 
                              X_scaled: np.ndarray,
                              features_df: pd.DataFrame) -> pd.DataFrame:
        """Add SHAP-based explanations for each player"""
        
        # For each player, identify top contributing features
        results_df['top_features_driving_score'] = None
        results_df['feature_contributions'] = None
        
        for idx in range(len(results_df)):
            # Get SHAP values for this player
            player_shap = self.shap_values[idx]
            
            # Get top 5 positive contributors
            top_positive_idx = np.argsort(player_shap)[-3:][::-1]
            top_positive_features = [
                {
                    'feature': self.feature_columns[i],
                    'contribution': float(player_shap[i]),
                    'value': float(X_scaled[idx][i])
                }
                for i in top_positive_idx if player_shap[i] > 0
            ]
            
            results_df.at[idx, 'feature_contributions'] = top_positive_features
            
            # Create human-readable explanation
            explanation = self._generate_explanation(
                features_df.iloc[idx], 
                top_positive_features
            )
            results_df.at[idx, 'top_features_driving_score'] = explanation
        
        return results_df
    
    @staticmethod
    def _generate_explanation(player_row: pd.Series, 
                             shap_features: List[Dict]) -> str:
        """Generate human-readable explanation of why player was scored high"""
        
        explanations = []
        
        # Map features to human-readable descriptions
        feature_descriptions = {
            'low_ownership_signal': 'owned by very few FPL managers',
            'ppg_momentum': 'strong recent form and point-scoring trend',
            'fixture_friendly': 'has favorable fixtures in next 4 gameweeks',
            'ppg_per_price': 'exceptional value for money',
            'value_score': 'budget player with solid output',
            'adjusted_breakout_score': 'high composite breakout potential',
            'minutes_per_game': 'guaranteed regular playing time',
            'outperforming': 'exceeding historical performance expectations',
            'wc_boost_factor': 'fresh from World Cup participation',
            'efficiency_attacking': 'strong goal and assist creation metrics',
            'efficiency_pressing': 'dominant in pressing and ball recovery',
            'transfer_in_rate': 'getting bought in by FPL managers rapidly',
            'xG90': 'exceeding expected goals per 90 minutes',
            'xA90': 'strong expected assists metrics',
            'ppg_vs_expectation': 'significantly outperforming position average'
        }
        
        for feature_dict in shap_features[:3]:  # Top 3 drivers
            feature_name = feature_dict['feature']
            if feature_name in feature_descriptions:
                explanations.append(feature_descriptions[feature_name])
            else:
                explanations.append(f"{feature_name} is favorable")
        
        return " | ".join(explanations) if explanations else "Diverse positive signals"


class PredictionPipeline:
    """Orchestrates complete prediction workflow"""
    
    @staticmethod
    def run_prediction(features_df: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
        """Execute full prediction pipeline from features to results"""
        
        logger.info("=== Starting Breakout Prediction Pipeline ===")
        logger.info(f"Timestamp: {datetime.now()}")
        
        # Initialize model
        model = BreakoutModel()
        
        # Train model (on heuristic labels if no historical data)
        model.train_model(features_df)
        
        # Generate predictions
        predictions = model.predict_breakouts(features_df, top_n=top_n)
        
        logger.info("=== Prediction Pipeline Complete ===")
        
        return predictions
    
    @staticmethod
    def format_output(predictions_df: pd.DataFrame) -> List[Dict]:
        """Format predictions for API/frontend consumption"""
        
        output = []
        
        for _, row in predictions_df.iterrows():
            output.append({
                'player_id': row['player_id'],
                'name': row['web_name'],
                'position': row['position'],
                'team': row['team'],
                'price': float(row['price']),
                'current_ownership': float(row['ownership']),
                'breakout_probability': float(row['breakout_probability']),
                'reasoning': row['top_features_driving_score'],
                'key_stats': row['feature_contributions'] if 'feature_contributions' in row else [],
            })
        
        return output


if __name__ == "__main__":
    # Test the model
    from data_collector import DataPipeline
    from feature_engineering import FeatureEngineer
    
    # Collect data
    candidates, fpl_data, fbref, understat = DataPipeline.run_fresh_collection()
    
    # Engineer features
    engineer = FeatureEngineer(candidates, fbref, understat)
    features = engineer.engineer_all_features()
    
    # Run prediction
    predictions = PredictionPipeline.run_prediction(features, top_n=50)
    
    print(predictions[['web_name', 'breakout_probability', 'top_features_driving_score']].head(10))
