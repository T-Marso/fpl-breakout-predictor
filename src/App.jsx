"""
FPL Breakout Predictor - React Frontend
Matrix-style UI with black background and green text
"""

import React, { useState } from 'react';
import './App.css';

export default function BreakoutPredictor() {
  const [view, setView] = useState('home'); // 'home', 'loading', 'results', 'detail'
  const [predictions, setPredictions] = useState([]);
  const [selectedPlayer, setSelectedPlayer] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Call the prediction API
  const calculatePredictions = async () => {
    setLoading(true);
    setError(null);
    setView('loading');

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          top_n: 50,
          include_details: true
        })
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const data = await response.json();

      if (data.status === 'success') {
        setPredictions(data.predictions);
        setView('results');
      } else {
        throw new Error(data.error || 'Prediction failed');
      }
    } catch (err) {
      setError(err.message);
      setView('home');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      {view === 'home' && (
        <Home onCalculate={calculatePredictions} error={error} />
      )}
      
      {view === 'loading' && (
        <Loading />
      )}
      
      {view === 'results' && (
        <Results 
          predictions={predictions} 
          onSelectPlayer={(player) => {
            setSelectedPlayer(player);
            setView('detail');
          }}
          onBack={() => setView('home')}
        />
      )}
      
      {view === 'detail' && selectedPlayer && (
        <PlayerDetail 
          player={selectedPlayer}
          onBack={() => setView('results')}
        />
      )}
    </div>
  );
}

// ============ HOME VIEW ============

function Home({ onCalculate, error }) {
  return (
    <div className="view home-view">
      <div className="home-content">
        <h1 className="matrix-title">player predictor</h1>
        
        {error && (
          <div className="error-banner">
            {error}
          </div>
        )}
        
        <button 
          className="calculate-button"
          onClick={onCalculate}
        >
          calculate
        </button>
        
        <div className="home-info">
          <p>Analyzing player data from multiple sources...</p>
          <p>Finding your next Mbeumo/Semenyo breakout</p>
        </div>
      </div>
    </div>
  );
}

// ============ LOADING VIEW ============

function Loading() {
  return (
    <div className="view loading-view">
      <div className="loading-container">
        <h2>scanning data sources</h2>
        <div className="loading-spinner">
          <div className="spinner"></div>
        </div>
        <p>collecting player data...</p>
        <p className="loading-substep">step 1: fetching fresh API data</p>
      </div>
    </div>
  );
}

// ============ RESULTS VIEW ============

function Results({ predictions, onSelectPlayer, onBack }) {
  return (
    <div className="view results-view">
      <div className="results-header">
        <h2>breakout candidates</h2>
        <p className="results-count">{predictions.length} players analyzed</p>
      </div>

      <div className="players-list">
        {predictions.map((player, index) => (
          <PlayerCard 
            key={player.player_id}
            player={player}
            rank={index + 1}
            onSelect={() => onSelectPlayer(player)}
          />
        ))}
      </div>

      <button className="back-button" onClick={onBack}>
        back to home
      </button>
    </div>
  );
}

function PlayerCard({ player, rank, onSelect }) {
  const positionColors = {
    1: '#8B7355', // GK - brown
    2: '#4169E1', // DEF - blue
    3: '#FFD700', // MID - gold
    4: '#FF6347'  // FWD - red
  };

  return (
    <div className="player-card">
      <div className="card-rank">#{rank}</div>
      
      <div className="card-content">
        <div className="player-info">
          <h3 className="player-name">{player.name}</h3>
          <div className="player-meta">
            <span className="player-position" style={{ 
              borderColor: positionColors[player.position] 
            }}>
              {getPositionName(player.position)}
            </span>
            <span className="player-team">{player.team}</span>
            <span className="player-price">£{player.price.toFixed(1)}m</span>
          </div>
          <div className="player-ownership">
            <span className="ownership-label">Current ownership:</span>
            <span className="ownership-value">{player.current_ownership.toFixed(2)}%</span>
          </div>
        </div>

        <div className="player-probability">
          <div className="probability-value">
            {player.breakout_probability.toFixed(0)}%
          </div>
          <div className="probability-bar">
            <div 
              className="probability-fill"
              style={{ width: `${player.breakout_probability}%` }}
            ></div>
          </div>
        </div>
      </div>

      <div className="card-reasoning">
        <p className="reasoning-text">
          {player.reasoning || 'Positive signals detected across multiple metrics'}
        </p>
      </div>

      <button className="learn-more-btn" onClick={onSelect}>
        learn more
      </button>
    </div>
  );
}

// ============ DETAIL VIEW ============

function PlayerDetail({ player, onBack }) {
  const [activeTab, setActiveTab] = useState('overview');

  return (
    <div className="view detail-view">
      <button className="back-button" onClick={onBack}>← back to results</button>

      <div className="detail-header">
        <h2>{player.name}</h2>
        <div className="detail-meta">
          <span>{getPositionName(player.position)}</span>
          <span>{player.team}</span>
          <span>£{player.price.toFixed(1)}m</span>
        </div>
      </div>

      <div className="probability-highlight">
        <span className="score-label">Breakout Probability</span>
        <span className="score-value">{player.breakout_probability.toFixed(0)}%</span>
      </div>

      <div className="tabs">
        <button 
          className={`tab ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => setActiveTab('overview')}
        >
          overview
        </button>
        <button 
          className={`tab ${activeTab === 'stats' ? 'active' : ''}`}
          onClick={() => setActiveTab('stats')}
        >
          detailed stats
        </button>
        <button 
          className={`tab ${activeTab === 'algorithm' ? 'active' : ''}`}
          onClick={() => setActiveTab('algorithm')}
        >
          algorithm breakdown
        </button>
      </div>

      <div className="tab-content">
        {activeTab === 'overview' && (
          <OverviewTab player={player} />
        )}
        {activeTab === 'stats' && (
          <StatsTab player={player} />
        )}
        {activeTab === 'algorithm' && (
          <AlgorithmTab player={player} />
        )}
      </div>
    </div>
  );
}

function OverviewTab({ player }) {
  return (
    <div className="tab-panel">
      <div className="stat-group">
        <h4>Key Signals</h4>
        <p className="reasoning-text">{player.reasoning}</p>
      </div>

      {player.key_stats && player.key_stats.length > 0 && (
        <div className="stat-group">
          <h4>Contributing Stats</h4>
          {player.key_stats.map((stat, idx) => (
            <div key={idx} className="stat-item">
              <span className="stat-name">{stat.feature}</span>
              <span className="stat-value">{stat.value.toFixed(2)}</span>
            </div>
          ))}
        </div>
      )}

      <div className="stat-group">
        <h4>Current Market</h4>
        <div className="stat-row">
          <span>Ownership:</span>
          <span className="value">{player.current_ownership.toFixed(2)}%</span>
        </div>
        <div className="stat-row">
          <span>Price:</span>
          <span className="value">£{player.price.toFixed(1)}m</span>
        </div>
      </div>
    </div>
  );
}

function StatsTab({ player }) {
  if (!player.key_stats || player.key_stats.length === 0) {
    return (
      <div className="tab-panel">
        <p>Loading detailed statistics...</p>
      </div>
    );
  }

  return (
    <div className="tab-panel">
      <h4>Stat Contributions to Score</h4>
      <div className="stats-breakdown">
        {player.key_stats.map((stat, idx) => (
          <div key={idx} className="stat-breakdown-item">
            <div className="stat-name">{formatStatName(stat.feature)}</div>
            <div className="stat-bars">
              <div className="stat-bar">
                <div className="stat-bar-fill" style={{
                  width: `${Math.min(100, Math.abs(stat.value) * 10)}%`
                }}></div>
              </div>
              <span className="stat-numeric">{stat.value.toFixed(2)}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function AlgorithmTab({ player }) {
  return (
    <div className="tab-panel">
      <div className="algorithm-explanation">
        <h4>How the Algorithm Scored This Player</h4>
        
        <div className="step">
          <span className="step-number">1</span>
          <div className="step-content">
            <h5>Candidate Filtering</h5>
            <p>Player selected due to: {'ownership < 5%' || 'price ≤ £6.5m'}</p>
          </div>
        </div>

        <div className="step">
          <span className="step-number">2</span>
          <div className="step-content">
            <h5>Feature Engineering</h5>
            <p>Computed 50+ derived features including form trends, fixture difficulty, value metrics, and underlying stats</p>
          </div>
        </div>

        <div className="step">
          <span className="step-number">3</span>
          <div className="step-content">
            <h5>XGBoost Model</h5>
            <p>Ran through machine learning model trained on historical player breakout patterns</p>
          </div>
        </div>

        <div className="step">
          <span className="step-number">4</span>
          <div className="step-content">
            <h5>SHAP Explanation</h5>
            <p>{player.reasoning}</p>
          </div>
        </div>

        <div className="step">
          <span className="step-number">5</span>
          <div className="step-content">
            <h5>Probability Ranking</h5>
            <p>Player assigned {player.breakout_probability.toFixed(0)}% likelihood of breakout in next 4 gameweeks</p>
          </div>
        </div>
      </div>
    </div>
  );
}

// ============ UTILITIES ============

function getPositionName(pos) {
  const positions = { 1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD' };
  return positions[pos] || 'Unknown';
}

function formatStatName(stat) {
  return stat
    .split('_')
    .map(word => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}
