# CIFAR-10 Classifier: my own CNN vs ResNet-18

Image classifier with two models, served by FastAPI, with a React + Tailwind frontend.

![dashboard](frontend/public/dashboard.png)

## Notebooks (run in order)
| Notebook | Topic |
|---|---|
| 01_data_and_convolution | Data, kernels, feature maps, stride, padding, pooling |
| 02_custom_cnn | My CNN: training, evaluation, export |
| 03_transfer_learning | ResNet-18: head training, fine-tuning, export |
| 04_optimizers_and_regularization | SGD, momentum, Adam, initialisation, regularisation |
| 05_failure_experiments | Bad learning rate, no BatchNorm, excess capacity |
| 06_compare_and_export | Accuracy, size, speed, ONNX check |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt ipykernel fastapi uvicorn python-multipart
python -m ipykernel install --user --name cifar10-cnn --display-name "Python (cifar10-cnn)"
```

## Train
1. Check the pipeline with `FAST_RUN = True` in `src/config.py`.
2. Set `FAST_RUN = False`, restart the kernel and rerun notebooks 02 and 03 (GPU recommended).
3. Run notebook 06 to compare the models.

## Run the app
Backend, from the project root:
```bash
uvicorn backend.main:app --reload
```
Frontend, in a second terminal:
```bash
cd frontend
npm install
npm run dev
```
The backend URL is `BACKEND_URL` in `frontend/.env` (default `http://127.0.0.1:8000`).

![API docs ](frontend/public/api_docs.png)

## Testing reminders
- Check `outputs/models/*.json`: `"fast_run": true` means the model is only a quick test run.
- Restart FastAPI after retraining so it loads the new models.
- Both models see the image at **32x32** (ResNet-18 then upscales it). Crop photos roughly square around the object.
- Only 10 classes exist: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Anything else still gets one of these labels.
- A high probability does not mean the answer is right.
- Judge models by test accuracy and the confusion matrix, not by one photo.

## Example: one cat screenshot
| Model | Output |
|---|---|
| ResNet-18 | 90% cat, 10% dog |
| Custom CNN | 81% dog, 10.1% cat, 3.1% horse |

_Training mode for this example: TODO (fast run or full run)._

A likely reason for the gap is that ResNet-18 starts from ImageNet features, while the custom CNN learns only from CIFAR-10. One image is an illustration, not proof.

## Results
| Model | Test accuracy | ONNX size | CPU ms/image |
|---|---|---|---|
| Custom CNN | TODO | TODO | TODO |
| ResNet-18 | TODO | TODO | TODO |