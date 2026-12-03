export default function AboutPage() {
  return (
    <div>
      <h2>About This App</h2>

      <h3>How Picks Are Generated</h3>
      <ol>
        <li>
          <strong>Data Ingestion</strong> — MLB game logs, Statcast leaderboards, weather and odds
          are fetched daily and stored as Parquet files in <code>data_files/processed/</code>.
        </li>
        <li>
          <strong>Feature Engineering</strong> — Per-game features (pitching matchup, team form,
          park factors, weather, implied odds) are assembled into a model-ready matrix.
        </li>
        <li>
          <strong>Model Prediction</strong> — Three XGBoost / LightGBM models output win
          probabilities for Moneyline, Run Line, and Totals markets.
        </li>
        <li>
          <strong>Edge Calculation</strong> — Model probability is compared to the bookmaker&apos;s
          implied probability (from American odds).
          <br />
          <code>edge = model_prob − implied_prob</code>
        </li>
        <li>
          <strong>Pick Filtering</strong> — Bets with positive edge above a minimum threshold are
          ranked by confidence tier and Kelly-sized.
        </li>
      </ol>

      <hr className="divider" />

      <h3>Models</h3>
      <table className="df-wrap" style={{ maxWidth: 640 }}>
        <thead>
          <tr>
            <th>Market</th>
            <th>Model</th>
            <th>Min Edge</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Underdog Moneyline</td>
            <td>XGBoost (<code>moneyline_xgb_v1</code>)</td>
            <td>+120 or longer</td>
          </tr>
          <tr>
            <td>Run Line ±1.5</td>
            <td>XGBoost (<code>spread_xgb_v1</code>)</td>
            <td>3 %</td>
          </tr>
          <tr>
            <td>Totals O/U</td>
            <td>LightGBM (<code>totals_lgbm_v1</code>)</td>
            <td>3 %</td>
          </tr>
        </tbody>
      </table>

      <hr className="divider" />

      <h3>Home Page Recommendations</h3>
      <p>The home page shows three markets per game using stats-based estimates:</p>
      <table className="df-wrap" style={{ maxWidth: 720 }}>
        <thead>
          <tr>
            <th>Market</th>
            <th>Estimation Method</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Moneyline</strong></td>
            <td>Win probability from current-season W% (logistic, +4% HFA) vs implied odds</td>
          </tr>
          <tr>
            <td><strong>Run Line ±1.5</strong></td>
            <td>Cover probability estimate = <code>win_prob^1.4</code> (empirical MLB cover model)</td>
          </tr>
          <tr>
            <td><strong>Over/Under</strong></td>
            <td>Expected total from team RS/G (historical) vs posted O/U line</td>
          </tr>
        </tbody>
      </table>
      <p>
        For ML-model-driven picks (XGBoost trained on 2020–2025 data), see the <strong>Models</strong> page.
      </p>

      <hr className="divider" />

      <h3>Confidence Tiers</h3>
      <table className="df-wrap" style={{ maxWidth: 640 }}>
        <thead>
          <tr>
            <th>Tier</th>
            <th>Edge</th>
            <th>Kelly Fraction</th>
            <th>Sizing</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>HIGH</td><td>&gt; 6 %</td><td>Half-Kelly</td><td>Full unit</td></tr>
          <tr><td>MEDIUM</td><td>3 – 6 %</td><td>Quarter-Kelly</td><td>Half unit</td></tr>
          <tr><td>LOW</td><td>1 – 3 %</td><td>Eighth-Kelly</td><td>Quarter unit</td></tr>
        </tbody>
      </table>

      <hr className="divider" />

      <h3>Data Sources</h3>
      <ul>
        <li><strong>Statcast / Baseball Savant</strong> — Pitch-level and Statcast leaderboard data via the <code>pybaseball</code> library.</li>
        <li><strong>MLB Stats API</strong> — Game schedules, scores, standings, and roster data.</li>
        <li><strong>Retrosheet</strong> — Historical game logs for long-range backtesting.</li>
        <li><strong>The Odds API</strong> — Opening and closing lines across major bookmakers.</li>
        <li><strong>ESPN Public API</strong> — Free live odds feed, no API key required.</li>
        <li><strong>Open-Meteo</strong> — Historical and forecast weather at ballpark locations.</li>
      </ul>

      <hr className="divider" />

      <h3>Technology Stack</h3>
      <table className="df-wrap" style={{ maxWidth: 640 }}>
        <thead>
          <tr>
            <th>Component</th>
            <th>Technology</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Dashboard</td><td>React + Vite (static SPA)</td></tr>
          <tr><td>ML Models</td><td>XGBoost, LightGBM, scikit-learn</td></tr>
          <tr><td>Data Storage</td><td>Apache Parquet (pyarrow), nightly JSON exports</td></tr>
          <tr><td>Charts</td><td>Plotly</td></tr>
          <tr><td>Scheduling</td><td>GitHub Actions (nightly during the season)</td></tr>
          <tr><td>Hosting</td><td>Cloudflare Pages</td></tr>
          <tr><td>Language</td><td>Python 3.11+ (pipeline), TypeScript (site)</td></tr>
        </tbody>
      </table>
    </div>
  )
}
