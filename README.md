# 🏏 IPL Win Predictor

Live **win probability** for the chasing team in an IPL match, ball by ball, using machine learning trained on every completed IPL chase.

🔗 **Live app:** _coming soon_

## ✨ Features

- **🎯 Live chase:** enter the target, score, wickets and overs to get each team's chance of winning
- **📊 Next-over swing chart:** see how 0 to 24 runs in the next over would change the odds
- **📈 Match replay:** pick a real IPL chase from the last two seasons and watch the win probability move ball by ball, with the biggest turning point highlighted

## 📊 Results (on matches the model never saw)

_Filled in automatically after the first training run._

## ⚙️ How it works

1. **Data:** ball-by-ball IPL data from [Cricsheet](https://cricsheet.org)
2. **Situations:** every ball of every completed chase becomes one example: runs left, balls left, wickets left, target, current and required run rate
3. **Labels:** did the chasing team win? Rain-affected (DLS) matches are left out
4. **Models:** gradient boosting with common-sense constraints (for example, more runs needed can never *raise* the win chance) versus logistic regression. The one with the better [Brier score](https://en.wikipedia.org/wiki/Brier_score) on unseen matches is kept
5. **Fair testing:** train/test split by match, so the model never sees any ball from a test match
6. **Automation:** a GitHub Actions workflow downloads the latest data, retrains the model and commits it every week

## 💻 Run it yourself

```bash
pip install -r requirements.txt
python train.py          # downloads the data, tests both models, saves the best one
streamlit run app.py     # opens the app in your browser
```

| File | What it does |
|---|---|
| `train.py` | Data download, features, model comparison and training |
| `app.py` | The Streamlit web app |
| `.github/workflows/train.yml` | Retrains the model on GitHub's servers |
| `win_model.pkl`, `replays.csv.gz`, `metrics.json` | Model, match replays and test results (created by training) |

## ⚠️ Limitations

- Doesn't know which players are batting or bowling, or the pitch conditions
- Treats every chase as a full 20-over innings

## 🛠️ Tech stack

Python · Pandas · scikit-learn · Streamlit · GitHub Actions

## 📄 License

MIT — see [LICENSE](LICENSE).
