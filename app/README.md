# Banglish Keys: web app

A working product for the thesis *Explainable Federated Learning for Banglish Next-Word Prediction using BanglishBERT*.

- **Frontend** (`frontend/`): the keyboard page (HTML/CSS/JavaScript, no build step). Typing on your **real keyboard lights up the same key** on the on-screen keyboard; clicking on-screen keys types too.
- **Backend** (`backend/`): a Python FastAPI server that loads your trained model and returns next-word suggestions and SHAP explanations. It uses exactly the same cleaning, normalization (hand rules + Banglish dictionary) and prediction method as the notebook, so the app shows the same suggestions as section 13 of the notebook.

```
banglish_keys_app/
├── backend/
│   ├── core.py          model: cleaning, normalization, prediction, SHAP
│   └── server.py        web server + API
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── model_bundle/        ← filled by 2_prepare_model.bat
├── export_for_app.py    used by 2_prepare_model.bat
├── 1_setup_once.bat, 2_prepare_model.bat, 3_start_app.bat
└── requirements.txt
```

## Quick start (Windows, no GPU needed)
Put this `banglish_keys_app` folder **inside your project folder**, next to `outputs`, the dataset CSV and the dictionary:

```
Maisha\
├── outputs\                         (from your notebook run: fed_model_..., results\...)
├── Final_Banglish_Dataset_FINAL.csv
├── Banglish Final Dictionary.xlsx
└── banglish_keys_app\
```

Then double-click, in this order:

| File | What it does | When |
|---|---|---|
| `1_setup_once.bat` | creates the Python environment "banglish" and installs the packages (needs internet, ~10 min) | once per PC |
| `2_prepare_model.bat` | copies your trained federated model from `outputs` into `model_bundle` and rebuilds the training normalization (~1 min, no GPU) | once after each new training run |
| `3_start_app.bat` | starts the app; the browser opens at **http://localhost:8000** | every time |

The badge at the top right shows **"Model connected · federated · cpu"** (or cuda) when everything works. Close the black window to stop the app.
If the badge shows **"Demo mode"**, the backend is not running (the suggestions are then sample data).

### Share it
- **Temporary link (PC must stay on):** `4_share_link.bat` (Cloudflare tunnel) while `3_start_app.bat` is running.
- **Permanent free link:** `5_publish_online.bat` converts the model for the browser (ONNX, int8, about 90 MB) and uploads the page to a free **Hugging Face static Space** (needs a free account and a *Write* access token). The model then runs inside each visitor's browser, so no paid server is needed. Link: `https://huggingface.co/spaces/<your-name>/banglish-keys`.

Alternative to step 2: notebook section 17 exports the same folder (`outputs\app_bundle_<run>`); copy it here as `model_bundle`.

## Using it
| Action | How |
|---|---|
| Type | your keyboard, or click the on-screen keys |
| Use the first suggestion | **Tab** or click it |
| Use another suggestion | click it in the bar or in the Top-5 list |
| Send the message | **Enter** (Shift+Enter = new line) |

The right panel shows the top-5 words with probabilities, the confidence of the best word, a **SHAP** explanation (exact Shapley values of up to the last 8 words for the top suggestion) and the **keystrokes saved** in this session (live KSS).

## API (for testing or other apps)
| Endpoint | Body | Returns |
|---|---|---|
| `GET /api/health` | – | model, device, test results |
| `POST /api/predict` | `{"text": "ami tomake ", "k": 5}` | `suggestions: [{word, prob}]`, the normalized context, latency. If the text does not end with a space, the last word is treated as being typed and only words starting with it are returned. |
| `POST /api/explain` | `{"text": "aaj amar mon "}` | top word, P with all / no words, SHAP value per word |

Interactive API docs: http://localhost:8000/docs

## Options
```
python server.py --bundle "D:\some\other\app_bundle_folder"   # use another exported model
python server.py --port 8080                                    # another port
python server.py --host 0.0.0.0                                 # open it from a phone on the same Wi-Fi: http://<PC-IP>:8000
python server.py --no-browser
```

## Notes for the thesis / demo
- The app is a **demonstration of inference**: the model was trained with federated learning in the notebook (raw text never left the clients). The app itself runs the trained model on your PC; it does not train.
- The backend uses the GPU if available, otherwise the CPU (slower SHAP, still usable).
