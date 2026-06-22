# 💊 MediRec AI — Advanced Drug Recommendation System

[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.3-green?style=flat-square&logo=flask)](https://flask.palletsprojects.com)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square&logo=scikit-learn)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)](LICENSE)

> An AI-powered drug recommendation system using **Content-Based Filtering** (TF-IDF + Cosine Similarity), **Sentiment Analysis**, and **Composite Scoring** — built with Python, Scikit-learn, and Flask.

---

## 🖥️ Screenshots

| Light Mode | Dark Mode |
|---|---|
| Clean card-based UI | Toggle with 🌙 button |

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 Content-Based Filtering | TF-IDF vectorization with bigrams + cosine similarity |
| 😊 Sentiment Analysis | Rule-based positive/negative sentiment scoring on reviews |
| 📊 Composite Ranking | Similarity (60%) + Rating (30%) + Sentiment (10%) combined score |
| 🌙 Dark / Light Mode | Toggle theme with one click |
| ⚡ Fast API | RESTful Flask endpoints with `/api/recommend`, `/api/stats`, `/api/conditions` |
| 🃏 Smart Cards | Drug cards with safety badge, star rating, match bar |
| 🔃 Sort Options | Sort by Best Match / Rating / Sentiment |
| 📋 Clipboard Copy | Click any card to copy drug name |
| 💊 Quick Chips | One-click common condition tags |
| 📱 Responsive | Mobile-friendly layout |

---

## 🧠 How the Algorithm Works

```
User Input → TF-IDF Transform → Cosine Similarity → Filter & Rank → Top N Results
```

### Composite Score Formula:
```
Final Score = 0.6 × Similarity + 0.4 × (0.5×Rating + 0.3×Sentiment + 0.2×Usefulness)
```

### Safety Level:
```
High    → Score ≥ 0.7
Moderate → Score ≥ 0.5
Low     → Score < 0.5
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.8+ |
| ML / NLP | Scikit-learn (TF-IDF, Cosine Similarity), NumPy, Pandas |
| Web Framework | Flask |
| Frontend | HTML5, CSS3 (CSS Variables, Grid), Vanilla JS |
| Fonts | Inter, DM Serif Display (Google Fonts) |
| Dataset | UCI Drug Review Dataset (Kaggle) |

---

## 📁 Project Structure

```
Drug-Recommendation-System/
│
├── app.py                    # Flask app with REST API endpoints
├── recommendation_engine.py  # Core ML: TF-IDF, sentiment, ranking
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
│
└── templates/
    └── index.html            # Advanced responsive UI
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Rapolu-mahanthi/Drug-Recommendation-System.git
cd Drug-Recommendation-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
Download from Kaggle: [UCI Drug Review Dataset](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018)

Place `drugsComTrain_raw.csv` in the project root folder.

### 4. Run the App
```bash
python app.py
```
Open: [http://localhost:5000](http://localhost:5000)

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main web UI |
| `POST` | `/api/recommend` | Get drug recommendations |
| `GET` | `/api/stats` | Dataset statistics |
| `GET` | `/api/conditions` | Top conditions list |
| `GET` | `/api/health` | Health check |

### Example API Call:
```bash
curl -X POST http://localhost:5000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"condition": "depression", "top_n": 6}'
```

### Example Response:
```json
{
  "drugs": [
    {
      "drugName": "Sertraline",
      "condition": "Depression",
      "rating": 8.5,
      "sentiment": 82,
      "similarity": 91.3,
      "safetyLevel": "High"
    }
  ],
  "count": 6,
  "query": "depression"
}
```

---

## 📊 Dataset Info

- **Source**: Kaggle — UCI Drug Review Dataset
- **Size**: ~161,000 patient reviews
- **Features Used**: `drugName`, `condition`, `review`, `rating`, `usefulCount`
- **Preprocessing**: Text cleaning, normalization, sentiment scoring, composite scoring

---

## 👨‍💻 Author

**Rapolu Mahanthi**
- 🎓 B.Tech — Artificial Intelligence & Data Science
- 📍 Hyderabad, India
- 🔗 [LinkedIn](https://www.linkedin.com/in/mahanthi-)
- 🐙 [GitHub](https://github.com/Rapolu-mahanthi)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

⭐ **If you found this project useful, please give it a star!**
