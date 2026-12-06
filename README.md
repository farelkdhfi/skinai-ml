# SkinAI — Machine Learning Service

FastAPI inference service for the SkinAI research application.

[Live application](https://skinai.my.id) · [API gateway](https://github.com/farelkdhfi/skinai-be) · [Frontend](https://github.com/farelkdhfi/skinai-fe)

## Features

- MobileNetV2-based classification of facial skin regions into Acne, Oily, and Normal categories.
- Region-aware and condition-aware aggregation of patch predictions.
- Grad-CAM visual explanations and composite facial condition maps.
- Condition-based skincare ingredient recommendations.
- Model and recommender initialization at service startup, with a health endpoint reporting readiness.

## Technology

Python, FastAPI, Uvicorn, TensorFlow/Keras, NumPy, OpenCV, pandas, scikit-learn.

## Local development

From the repository root, create an isolated Python environment compatible with the pinned dependencies in `requirements.txt`.

```sh
python -m venv .venv
```

Activate the environment, then run:

```sh
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 5000
```

The default model path is `models/mobilenetv2_skin_analysis.h5` and the ingredient dataset path is `data/ingredientsList.csv`. These can be configured using `MODEL_PATH` and `INGREDIENTS_PATH` environment variables. Ensure required model assets are available before starting.

Check `/health` for model and recommender readiness and `/docs` for the generated API documentation.

## Service boundaries

The Express gateway handles application-facing authentication and data operations. This service is intended for inference behind that gateway, not unrestricted public exposure.

## Research scope

SkinAI is a research-oriented skin analysis application, not a clinical diagnostic tool. Model accuracy and clinical effectiveness are not established by this README.
