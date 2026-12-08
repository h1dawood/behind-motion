# Contributing

1. Fork the repository and create a branch: `git checkout -b feature/my-idea`.
2. Install the dev tools: `pip install -r requirements-dev.txt`.
3. Run the tests before you push: `pytest -q tests`.
4. If you change the predictor, rerun `python evaluation/eval_ethucy.py` and include the new numbers in your pull request.
5. Keep the interface free of emoji: use the SVG icons in `web/index.html`.
