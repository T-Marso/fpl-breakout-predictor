"""
FPL Breakout Predictor - Data Collection Module
Scrapes fresh data from multiple sources on each run (no caching between runs)
"""

import requests
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import time
from datetime import datetime, timedelta
import json
import logging
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FPLDataCollector:
    """Collects fresh data from all sources for each prediction run"""
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.fpl_players = None
        self.fbref_stats = None
        self.understat_stats = None
        self.fixture_data = None
        
    # ============ FPL API ============
    
    def fetch_fpl_data(self) -> pd.DataFrame:
        """Fetch current player data from official FPL API"""
        logger.info("Fetching FPL API data...")
        
        try:
            # Get all players
            url = "https://fantasy.premierleague.com/api/element-types/"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            # Get player data
            url = "https://fantasy.premierleague.com/api/element/"
            response = requests.get(url, headers=self.headers, timeout=10)
            players_raw = response.json()
            
            players_list = []
            for player in players_raw:
                players_list.append({
                    'player_id': player.get('id'),
                    'first_name': player.get('first_name', ''),
                    'second_name': player.get('second_name', ''),
                    'web_name': player.get('web_name', ''),
                    'position': player.get('element_type'),  # 1=GK, 2=DEF, 3=MID, 4=FWD
                    'team': player.get('team'),
                    'price': player.get('now_cost', 0) / 10,  # Convert to £m
                    'ownership': player.get('selected_by_percent', 0),
                    'ppg': player.get('points_per_game', 0),
                    'total_points': player.get('total_points', 0),
                    'minutes': player.get('minutes', 0),
                    'games': player.get('games_played', 0),
                    'status': player.get('status', 'a'),  # a=available, u=unavailable
                    'news': player.get('news', ''),
                    'transfers_in': player.get('transfers_in_event', 0),
                    'transfers_out': player.get('transfers_out_event', 0),
                })
            
            df = pd.DataFrame(players_list)
            
            # Fetch fixture difficulty
            df['fdr_next_4'] = self._get_fixture_difficulty(df)
            
            logger.info(f"Fetched {len(df)} players from FPL API")
            self.fpl_players = df
            return df
            
        except Exception as e:
            logger.error(f"Error fetching FPL data: {e}")
            raise
    
    def _get_fixture_difficulty(self, players_df: pd.DataFrame) -> pd.Series:
        """Get fixture difficulty rating for next 4 gameweeks"""
        try:
            # Get fixtures
            url = "https://fantasy.premierleague.com/api/fixtures/"
            response = requests.get(url, headers=self.headers, timeout=10)
            fixtures = response.json()
            
            # Get team difficulty
            url = "https://fantasy.premierleague.com/api/teams/"
            response = requests.get(url, headers=self.headers, timeout=10)
            teams = response.json()
            
            team_difficulty = {}
            for fixture in fixtures:
                if fixture.get('event'):  # Current/future gameweek
                    team_id = fixture['team_a']
                    difficulty = fixture.get('team_a_difficulty', 3)
                    if team_id not in team_difficulty:
                        team_difficulty[team_id] = []
                    team_difficulty[team_id].append(difficulty)
                    
                    team_id = fixture['team_h']
                    difficulty = fixture.get('team_h_difficulty', 3)
                    if team_id not in team_difficulty:
                        team_difficulty[team_id] = []
                    team_difficulty[team_id].append(difficulty)
            
            # Average FDR for next 4 gameweeks
            fdr_next_4 = players_df['team'].map(
                lambda x: np.mean(team_difficulty.get(x, [3, 3, 3, 3])[:4])
            )
            
            return fdr_next_4
            
        except Exception as e:
            logger.warning(f"Could not fetch fixture difficulty: {e}")
            return pd.Series([3.0] * len(players_df))
    
    # ============ FBRef Stats ============
    
    def fetch_fbref_stats(self) -> pd.DataFrame:
        """Scrape detailed stats from FBRef"""
        logger.info("Scraping FBRef data...")
        
        try:
            # Main EPL page with player stats
            url = "https://fbref.com/en/comps/9/stats/Premier-League-Stats"
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the main stats table
            table = soup.find('table', {'id': 'stats_playing_time'})
            if not table:
                logger.warning("Could not find FBRef table")
                return pd.DataFrame()
            
            df = pd.read_html(str(table))[0]
            
            # Flatten multi-level columns
            df.columns = [' '.join(col).strip() if col[1] else col[0] 
                         for col in df.columns.values]
            
            # Get advanced stats table for XG/XA
            url = "https://fbref.com/en/comps/9/2024/shooting/2024-Premier-League-Stats"
            response = requests.get(url, headers=self.headers, timeout=15)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            table = soup.find('table', {'id': 'stats_shooting'})
            if table:
                shooting_df = pd.read_html(str(table))[0]
                # Merge with main df
            
            logger.info(f"Scraped FBRef data for players")
            self.fbref_stats = df
            return df
            
        except Exception as e:
            logger.error(f"Error scraping FBRef: {e}")
            return pd.DataFrame()
    
    # ============ Understat Stats ============
    
    def fetch_understat_stats(self) -> pd.DataFrame:
        """Fetch advanced stats from Understat API"""
        logger.info("Fetching Understat data...")
        
        try:
            # Understat player stats endpoint
            url = "https://understat.com/league/EPL"
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract JSON data from page
            script_tag = soup.find('script', {'type': 'application/json'})
            if script_tag:
                data = json.loads(script_tag.string)
                players_list = []
                
                for player_id, player_data in data.get('players', {}).items():
                    players_list.append({
                        'player_id_us': player_id,
                        'player_name': player_data.get('player_name', ''),
                        'xG90': player_data.get('xG90', 0),
                        'xA90': player_data.get('xA90', 0),
                        'shots_per_90': player_data.get('shots_per_90', 0),
                        'key_passes_per_90': player_data.get('key_passes', 0),
                        'dribbles_per_90': player_data.get('dribbles', 0),
                        'pressures_per_90': player_data.get('pressures', 0),
                        'pressure_success': player_data.get('pressure_success', 0),
                    })
                
                df = pd.DataFrame(players_list)
                logger.info(f"Fetched Understat data for {len(df)} players")
                self.understat_stats = df
                return df
            
            return pd.DataFrame()
            
        except Exception as e:
            logger.warning(f"Error fetching Understat: {e}")
            return pd.DataFrame()
    
    # ============ World Cup Data ============
    
    def fetch_world_cup_data(self) -> Dict[str, Dict]:
        """
        Fetch World Cup participation data
        Returns dict: {player_name: {'played': bool, 'minutes': int, 'rating': float}}
        """
        logger.info("Fetching World Cup participation data...")
        
        # This would ideally come from a data file or API
        # For now, we'll create a minimal structure
        # In production, you'd scrape Wikipedia or use transfermarkt
        
        wc_data = {
            # Example structure - would be populated from actual source
            # "Harry Kane": {"played": True, "minutes": 480, "rating": 8.2},
        }
        
        # TODO: Implement proper WC scraping from transfermarkt or similar
        # For MVP, can use hardcoded data from last tournament
        
        return wc_data
    
    # ============ Consolidated Data ============
    
    def get_combined_data(self) -> pd.DataFrame:
        """Combine all sources into single player dataframe"""
        logger.info("Combining data from all sources...")
        
        # Start with FPL data (most reliable)
        combined = self.fpl_players.copy()
        
        # Filter for candidates: ownership < 5% OR price <= 6.5
        combined = combined[
            (combined['ownership'] < 5.0) | (combined['price'] <= 6.5)
        ]
        
        # Filter out unavailable/injured players
        combined = combined[combined['status'] == 'a']
        
        # Filter for minimum playing time (>90 minutes)
        combined = combined[combined['minutes'] >= 90]
        
        logger.info(f"Candidate pool after filtering: {len(combined)} players")
        
        return combined


class DataPipeline:
    """Main orchestration for data collection"""
    
    @staticmethod
    def run_fresh_collection() -> pd.DataFrame:
        """Execute fresh data collection from all sources"""
        logger.info("=== Starting Fresh Data Collection ===")
        logger.info(f"Timestamp: {datetime.now()}")
        
        collector = FPLDataCollector()
        
        # Collect from all sources
        fpl_data = collector.fetch_fpl_data()
        fbref_data = collector.fetch_fbref_stats()
        understat_data = collector.fetch_understat_stats()
        
        # Get combined candidate pool
        candidates = collector.get_combined_data()
        
        logger.info(f"=== Data Collection Complete ===")
        logger.info(f"Total candidates for modeling: {len(candidates)}")
        
        return candidates, fpl_data, fbref_data, understat_data


if __name__ == "__main__":
    # Test the collector
    collector = FPLDataCollector()
    fpl = collector.fetch_fpl_data()
    print(fpl.head())
