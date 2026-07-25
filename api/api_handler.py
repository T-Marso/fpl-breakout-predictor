"""
Vercel Serverless Function - FPL Breakout Predictor API
Orchestrates data collection → feature engineering → prediction
"""

import json
import logging
from datetime import datetime
import sys
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import our modules
from data_collector import DataPipeline as DataCollectorPipeline
from feature_engineering import FeatureEngineer
from breakout_model import PredictionPipeline, BreakoutModel

# Configure for Vercel (disable cache for real-time predictions)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def handler(request):
    """
    Main handler for Vercel serverless function
    Receives POST request to calculate breakout predictions
    """
    
    try:
        # Handle CORS preflight
        if request.method == 'OPTIONS':
            return create_response(200, {'status': 'ok'})
        
        # Only accept POST requests
        if request.method != 'POST':
            return create_response(400, {'error': 'Only POST requests accepted'})
        
        logger.info("=== PREDICTION REQUEST RECEIVED ===")
        logger.info(f"Timestamp: {datetime.now()}")
        
        # Parse request body
        try:
            body = request.get_json() if hasattr(request, 'get_json') else json.loads(request.body)
        except:
            body = {}
        
        # Get parameters
        top_n = body.get('top_n', 50)
        include_details = body.get('include_details', True)
        
        logger.info(f"Requesting top {top_n} players")
        
        # ========== STEP 1: COLLECT DATA ==========
        logger.info("STEP 1: Collecting fresh data from all sources...")
        try:
            candidates, fpl_data, fbref, understat = DataCollectorPipeline.run_fresh_collection()
            logger.info(f"✓ Collected data for {len(candidates)} candidate players")
        except Exception as e:
            logger.error(f"✗ Data collection failed: {e}")
            return create_response(500, {
                'error': 'Data collection failed',
                'details': str(e)
            })
        
        # ========== STEP 2: ENGINEER FEATURES ==========
        logger.info("STEP 2: Engineering predictive features...")
        try:
            engineer = FeatureEngineer(candidates, fbref, understat)
            features = engineer.engineer_all_features()
            logger.info(f"✓ Engineered {len(features.columns)} features")
        except Exception as e:
            logger.error(f"✗ Feature engineering failed: {e}")
            return create_response(500, {
                'error': 'Feature engineering failed',
                'details': str(e)
            })
        
        # ========== STEP 3: PREDICT BREAKOUTS ==========
        logger.info("STEP 3: Running XGBoost model for predictions...")
        try:
            predictions = PredictionPipeline.run_prediction(features, top_n=top_n)
            logger.info(f"✓ Generated predictions for {len(predictions)} candidates")
        except Exception as e:
            logger.error(f"✗ Prediction failed: {e}")
            return create_response(500, {
                'error': 'Prediction failed',
                'details': str(e)
            })
        
        # ========== STEP 4: FORMAT OUTPUT ==========
        logger.info("STEP 4: Formatting output...")
        try:
            output_data = PredictionPipeline.format_output(predictions)
            logger.info(f"✓ Formatted {len(output_data)} results")
        except Exception as e:
            logger.error(f"✗ Formatting failed: {e}")
            return create_response(500, {
                'error': 'Output formatting failed',
                'details': str(e)
            })
        
        # ========== SUCCESS ==========
        logger.info("=== PREDICTION COMPLETE ===")
        
        response_body = {
            'status': 'success',
            'timestamp': datetime.now().isoformat(),
            'results_count': len(output_data),
            'top_n_requested': top_n,
            'predictions': output_data,
            'metadata': {
                'total_candidates_analyzed': len(candidates),
                'total_features_engineered': len(features.columns),
                'model_type': 'XGBoost',
                'prediction_target': '4-week breakout probability'
            }
        }
        
        return create_response(200, response_body)
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return create_response(500, {
            'error': 'Unexpected server error',
            'details': str(e)
        })


def create_response(status_code: int, body: dict):
    """Create properly formatted HTTP response"""
    
    return {
        'statusCode': status_code,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type'
        },
        'body': json.dumps(body)
    }


# ============ DETAIL ENDPOINT ============

def detail_handler(request):
    """
    Get detailed breakdown for a specific player
    Shows exactly how the algorithm scored them
    """
    
    try:
        if request.method == 'OPTIONS':
            return create_response(200, {'status': 'ok'})
        
        if request.method != 'GET':
            return create_response(400, {'error': 'Only GET requests accepted'})
        
        # Get player_id from query params
        player_id = request.args.get('player_id')
        if not player_id:
            return create_response(400, {'error': 'player_id required'})
        
        logger.info(f"Detail request for player {player_id}")
        
        # Run full pipeline
        candidates, fpl_data, fbref, understat = DataCollectorPipeline.run_fresh_collection()
        engineer = FeatureEngineer(candidates, fbref, understat)
        features = engineer.engineer_all_features()
        
        # Find player
        player_features = features[features['player_id'].astype(str) == str(player_id)]
        
        if len(player_features) == 0:
            return create_response(404, {'error': 'Player not found'})
        
        # Generate detailed breakdown
        player = player_features.iloc[0]
        
        # Create detailed stats breakdown
        stats_breakdown = {
            'ownership_analysis': {
                'current_ownership': float(player['ownership']),
                'ownership_percentile': float(player.get('ownership_percentile', 0)),
                'is_low_ownership': bool(player.get('low_ownership_signal', False)),
                'potential_ownership_growth': 'High' if player['ownership'] < 2 else 'Medium' if player['ownership'] < 4 else 'Low'
            },
            'form_analysis': {
                'current_ppg': float(player['ppg']),
                'average_ppg': float(player.get('avg_ppg', player['ppg'])),
                'momentum_signal': float(player.get('ppg_momentum', 0)),
                'minutes_per_game': float(player['minutes_per_game']),
                'form_trend': 'Improving' if player.get('ppg_momentum', 0) > 0 else 'Declining'
            },
            'fixture_analysis': {
                'avg_fdr_next_4': float(player['fdr_next_4']),
                'fixture_rating': 'Favorable' if player['fdr_next_4'] < 3 else 'Moderate' if player['fdr_next_4'] < 3.5 else 'Difficult',
                'fixture_friendly_flag': bool(player.get('fixture_friendly', False))
            },
            'value_analysis': {
                'price': float(player['price']),
                'ppg_per_price': float(player.get('ppg_per_price', 0)),
                'value_score': float(player.get('value_score', 0)),
                'percentile_vs_position': float(player.get('price_percentile', 0))
            },
            'underlying_stats': {
                'xg_90': float(player.get('xg_90', 0)),
                'xa_90': float(player.get('xa_90', 0)),
                'defensive_actions_90': float(player.get('defensive_actions_90', 0)),
                'progressive_carries_90': float(player.get('progressive_carries_90', 0))
            },
            'special_signals': {
                'world_cup_boost': float(player.get('wc_boost_factor', 0)),
                'outperforming_expectation': bool(player.get('outperforming', False)),
                'transfer_momentum': float(player.get('transfer_in_rate', 0))
            }
        }
        
        response_body = {
            'status': 'success',
            'player': {
                'id': player['player_id'],
                'name': player['web_name'],
                'position': player['pos_name'],
                'team': player['team'],
                'price': float(player['price']),
                'breakout_probability': float(player.get('breakout_probability', 0))
            },
            'detailed_analysis': stats_breakdown,
            'key_drivers': player.get('top_features_driving_score', 'Analysis incomplete'),
            'next_steps': get_next_steps(player)
        }
        
        return create_response(200, response_body)
    
    except Exception as e:
        logger.error(f"Detail handler error: {e}", exc_info=True)
        return create_response(500, {'error': str(e)})


def get_next_steps(player_row) -> list:
    """Generate actionable next steps based on player analysis"""
    
    steps = []
    
    if player_row.get('low_ownership_signal'):
        steps.append("This player is severely underowned - early entry is critical")
    
    if player_row.get('fixture_friendly'):
        steps.append("Favorable fixtures ahead - ideal time to bring into your squad")
    
    if player_row.get('ppg_momentum', 0) > 0.5:
        steps.append("Strong recent form - likelihood of continued points is high")
    
    if player_row.get('minutes_per_game', 0) > 70:
        steps.append("Guaranteed regular minutes - injury/rotation risk is low")
    
    if player_row.get('ppg_per_price', 0) > 0.7:
        steps.append("Outstanding value at current price - good long-term hold")
    
    if player_row.get('wc_boost_factor', 0) > 0:
        steps.append("Fresh from World Cup - confidence and fitness likely high")
    
    return steps if steps else ["Monitor this player for the next 1-2 gameweeks"]


# ============ HEALTH CHECK ============

def health_handler(request):
    """Health check endpoint"""
    
    return create_response(200, {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'FPL Breakout Predictor'
    })
