import os
import shutil
import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

from huggingface_hub import hf_hub_download

# =========================
# CONFIG
# =========================
MODEL_REPO_ID = "moheldamaty/cancer-classifier-model"  # HuggingFace model repo
MODEL_FILENAME = "main_cancer_model.keras"             # file you uploaded there

# =========================
# FASTAPI APP
# =========================
app = FastAPI()

# Allow your mobile app (and everyone) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for dev; later you can restrict
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# CLASS NAMES & SUBCLASSES
# (same as your Gradio code)
# =========================
class_names = [
    "ALL", "Bladder Cancer", "Brain Cancer", "Breast Cancer", "Cervical Cancer",
    "Esophageal Cancer", "Kidney Cancer", "Lung and Colon Cancer", "Lymphoma",
    "Oral Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Skin Cancer", "Thyroid Cancer"
]

subclasses = {
    "ALL": ["all_benign", "all_early", "all_pre", "all_pro"],
    "Bladder Cancer": ["bladder_muscle_invasive", "bladder_non_muscle_invasive"],
    "Brain Cancer": ["brain_glioma", "brain_menin", "brain_tumor"],
    "Breast Cancer": ["breast_benign", "breast_malignant"],
    "Cervical Cancer": ["cervix_dyk", "cervix_koc", "cervix_mep", "cervix_pab", "cervix_sfi"],
    "Esophageal Cancer": ["esophagus_benign", "esophagus_malignant"],
    "Kidney Cancer": ["kidney_normal", "kidney_tumor"],
    "Lung and Colon Cancer": ["colon_aca", "colon_bnt", "lung_aca", "lung_bnt", "lung_scc"],
    "Lymphoma": ["lymph_cll", "lymph_fl", "lymph_mcl"],
    "Oral Cancer": ["oral_normal", "oral_scc"],
    "Ovarian Cancer": [
        "ovarian_clear_cell_carcinoma", "ovarian_endometrioid",
        "ovarian_low_grade_serous", "ovarian_mucinous_carcinoma",
        "ovarian_high_grade_serous_carcinoma"
    ],
    "Pancreatic Cancer": ["pancreatic_normal", "pancreatic_tumor"],
    "Skin Cancer": [
        "Skin_Acne", "Skin_Actinic Keratosis", "Skin_Basal Cell Carcinoma",
        "Skin_Chickenpox", "Skin_Dermato Fibroma", "Skin_Dyshidrotic Eczema",
        "Skin_Melanoma", "Skin_Nail Fungus", "Skin_Nevus", "Skin_Normal Skin",
        "Skin_Pigmented Benign Keratosis", "Skin_Ringworm", "Skin_Seborrheic Keratosis",
        "Skin_Squamous Cell Carcinoma", "Skin_Vascular Lesion"
    ],
    "Thyroid Cancer": ["thyroid_benign", "thyroid_malignant"]
}

loaded_submodels = {}
main_model = None

# =========================
# MODEL LOADING
# =========================
def ensure_main_model():
    global main_model
    if main_model is not None:
        return

    # If model file is not present locally, download from HuggingFace
    if not os.path.exists(MODEL_FILENAME):
        print(f"[INFO] {MODEL_FILENAME} not found. Downloading from HuggingFace...")
        downloaded_path = hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=MODEL_FILENAME,
            repo_type="model"
        )
        # copy so that future loads use a stable local path
        shutil.copy(downloaded_path, MODEL_FILENAME)

    print(f"[INFO] Loading main model from {MODEL_FILENAME}...")
    main_model = load_model(MODEL_FILENAME)
    print("[INFO] Main model loaded successfully.")


def preprocess_image(img: Image.Image):
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def load_submodel(cancer_type: str):
    if cancer_type not in loaded_submodels:
        submodel_name = f"{cancer_type.lower().replace(' ', '_')}_model.keras"
        if os.path.exists(submodel_name):
            loaded_submodels[cancer_type] = load_model(submodel_name)
        else:
            loaded_submodels[cancer_type] = None
    return loaded_submodels[cancer_type]


def predict_image(img: Image.Image):
    ensure_main_model()

    img_array = preprocess_image(img)

    # Main prediction
    main_pred = main_model.predict(img_array)
    main_index = int(np.argmax(main_pred))
    cancer_type = class_names[main_index]
    main_confidence = float(main_pred[0][main_index])

    # Subclass prediction (will only work if submodel files exist on disk)
    submodel = load_submodel(cancer_type)
    if submodel:
        sub_pred = submodel.predict(img_array)
        if len(sub_pred[0]) == len(subclasses[cancer_type]):
            sub_index = int(np.argmax(sub_pred))
            subclass_name = subclasses[cancer_type][sub_index]
            subclass_confidence = float(sub_pred[0][sub_index])
        else:
            subclass_name = None
            subclass_confidence = None
    else:
        subclass_name = None
        subclass_confidence = None

    return {
        "cancer_type": cancer_type,
        "confidence": main_confidence,
        "subclass": subclass_name,
        "subclass_confidence": subclass_confidence
    }


# =========================
# API ROUTES
# =========================
@app.get("/")
def root():
    return {"status": "ok", "message": "Cancer classifier backend is running."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Receive an image file, run the model, return JSON.
    Field name must be 'file' from the client.
    """
    image = Image.open(file.file).convert("RGB")
    result = predict_image(image)
    return result
