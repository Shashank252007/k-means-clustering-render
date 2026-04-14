from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np

# ── Load model ────────────────────────────────────────────────────────────────
model = joblib.load("kmeans_model.pkl")

# ── Cluster descriptions ──────────────────────────────────────────────────────
CLUSTER_INFO = {
    0: ("Average Income, Average Spender",
        "Moderate income and moderate spending. Responds well to standard promotions."),
    1: ("High Income, High Spender 🌟",
        "Premium customer. Ideal for luxury products and exclusive membership offers."),
    2: ("Low Income, High Spender 🛍️",
        "Impulse buyer. Responds strongly to discounts and flash sales."),
    3: ("High Income, Low Spender 💼",
        "Earns well but spends conservatively. Needs loyalty rewards to convert."),
    4: ("Low Income, Low Spender 🔍",
        "Budget-conscious. Best targeted with budget-friendly essential deals."),
}

# ── HTML template ─────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Mall Customer Segmentation</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 20px;
    }

    .card {
      background: white;
      border-radius: 20px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.18);
      padding: 44px 40px;
      width: 100%;
      max-width: 540px;
    }

    .header { text-align: center; margin-bottom: 32px; }
    .header h1 { font-size: 1.75rem; color: #1a202c; margin-bottom: 6px; }
    .header p  { color: #718096; font-size: 0.93rem; }

    label {
      display: block;
      font-weight: 600;
      color: #2d3748;
      margin-bottom: 5px;
      font-size: 0.95rem;
    }

    .hint { font-size: 0.80rem; color: #a0aec0; margin-bottom: 6px; }

    input[type=number] {
      width: 100%;
      padding: 11px 14px;
      border: 1.5px solid #e2e8f0;
      border-radius: 10px;
      font-size: 1rem;
      margin-bottom: 22px;
      transition: border-color 0.2s, box-shadow 0.2s;
      color: #2d3748;
    }

    input[type=number]:focus {
      outline: none;
      border-color: #667eea;
      box-shadow: 0 0 0 3px rgba(102,126,234,0.15);
    }

    button {
      width: 100%;
      padding: 13px;
      background: linear-gradient(135deg, #667eea, #764ba2);
      color: white;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      letter-spacing: 0.3px;
      transition: opacity 0.2s, transform 0.1s;
    }

    button:hover  { opacity: 0.92; }
    button:active { transform: scale(0.98); }

    .result {
      margin-top: 26px;
      padding: 22px;
      background: #ebf4ff;
      border-left: 4px solid #667eea;
      border-radius: 12px;
      display: none;
    }

    .result h2 {
      color: #2b6cb0;
      font-size: 1.05rem;
      margin-bottom: 10px;
    }

    .result p { color: #2d3748; font-size: 0.93rem; line-height: 1.65; }

    .centroid {
      margin-top: 14px;
      padding: 10px 14px;
      background: #fff;
      border-radius: 8px;
      font-size: 0.87rem;
      color: #4a5568;
      border: 1px solid #e2e8f0;
    }

    .error {
      margin-top: 18px;
      padding: 13px 16px;
      background: #fff5f5;
      border-left: 4px solid #fc8181;
      border-radius: 10px;
      color: #c53030;
      font-size: 0.92rem;
      display: none;
    }

    .table-wrap { margin-top: 32px; }
    .table-wrap h3 { font-size: 0.95rem; color: #4a5568; margin-bottom: 10px; }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
    }

    th {
      background: #667eea;
      color: white;
      padding: 9px 12px;
      text-align: left;
    }

    td { padding: 8px 12px; color: #2d3748; border-bottom: 1px solid #e2e8f0; }
    tr:last-child td { border-bottom: none; }
    tr:nth-child(even) td { background: #f7fafc; }
  </style>
</head>
<body>
  <div class="card">

    <div class="header">
      <h1>🏬 Mall Customer Segmentation</h1>
      <p>K-Means Clustering &mdash; predict which customer segment a person belongs to</p>
    </div>

    <label>Annual Income (k$)</label>
    <p class="hint">Enter a value between 0 and 150</p>
    <input type="number" id="income" placeholder="e.g. 60" min="0" max="150"/>

    <label>Spending Score (1–100)</label>
    <p class="hint">Enter a value between 1 and 100</p>
    <input type="number" id="score" placeholder="e.g. 50" min="1" max="100"/>

    <button onclick="predict()">Predict Cluster</button>

    <div class="result" id="result">
      <h2 id="cluster-title"></h2>
      <p  id="cluster-desc"></p>
      <div class="centroid" id="centroid"></div>
    </div>

    <div class="error" id="error"></div>

    <div class="table-wrap">
      <h3>📌 Cluster Reference</h3>
      <table>
        <tr>
          <th>Cluster</th>
          <th>Segment</th>
          <th>Customers</th>
        </tr>
        <tr><td>0</td><td>Average Income, Average Spender</td><td>81</td></tr>
        <tr><td>1</td><td>High Income, High Spender</td><td>39</td></tr>
        <tr><td>2</td><td>Low Income, High Spender</td><td>22</td></tr>
        <tr><td>3</td><td>High Income, Low Spender</td><td>35</td></tr>
        <tr><td>4</td><td>Low Income, Low Spender</td><td>23</td></tr>
      </table>
    </div>

  </div>

  <script>
    async function predict() {
      const income  = parseFloat(document.getElementById('income').value);
      const score   = parseFloat(document.getElementById('score').value);
      const resDiv  = document.getElementById('result');
      const errDiv  = document.getElementById('error');

      resDiv.style.display = 'none';
      errDiv.style.display = 'none';

      if (isNaN(income) || isNaN(score)) {
        errDiv.textContent = '⚠️ Please enter valid numbers for both fields.';
        errDiv.style.display = 'block';
        return;
      }

      if (income < 0 || income > 150) {
        errDiv.textContent = '⚠️ Annual Income must be between 0 and 150.';
        errDiv.style.display = 'block';
        return;
      }

      if (score < 1 || score > 100) {
        errDiv.textContent = '⚠️ Spending Score must be between 1 and 100.';
        errDiv.style.display = 'block';
        return;
      }

      try {
        const resp = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ annual_income: income, spending_score: score })
        });

        const data = await resp.json();

        if (data.error) {
          errDiv.textContent = '⚠️ ' + data.error;
          errDiv.style.display = 'block';
        } else {
          document.getElementById('cluster-title').textContent =
            'Cluster ' + data.cluster + ' — ' + data.label;
          document.getElementById('cluster-desc').textContent = data.description;
          document.getElementById('centroid').textContent =
            '📍 Centroid → Income: ' + data.centroid_income +
            ' k$   |   Score: ' + data.centroid_score;
          resDiv.style.display = 'block';
        }

      } catch (e) {
        errDiv.textContent = '⚠️ Server error. Please try again.';
        errDiv.style.display = 'block';
      }
    }
  </script>
</body>
</html>
"""

# ── Flask routes ──────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data           = request.get_json()
        annual_income  = float(data["annual_income"])
        spending_score = float(data["spending_score"])

        features = np.array([[annual_income, spending_score]])
        cluster  = int(model.predict(features)[0])

        label, description = CLUSTER_INFO[cluster]
        centroid = model.cluster_centers_[cluster]

        return jsonify({
            "cluster"         : cluster,
            "label"           : label,
            "description"     : description,
            "centroid_income" : round(float(centroid[0]), 2),
            "centroid_score"  : round(float(centroid[1]), 2),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)