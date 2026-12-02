"""Pipeline MLOps orchestre avec Prefect (tasks + flows)."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import model_pipeline as mp

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = str(PROJECT_DIR / "Churn_Modelling.csv")
MODEL_PATH = str(PROJECT_DIR / "model.joblib")
SCALER_PATH = str(PROJECT_DIR / "scaler.joblib")
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(args):
    """Execute une commande dans le dossier du projet, echoue si erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(args))
    result = subprocess.run(args, cwd=PROJECT_DIR, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr or result.stdout)
        raise RuntimeError(f"Echec : {' '.join(args)}")


@task(name="Recuperer le depot Git")
def sync_repo():
    """Met a jour le projet depuis le depot Git distant."""
    logger = get_run_logger()
    if (PROJECT_DIR / ".git").exists():
        run_cmd(["git", "pull", "--ff-only"])
    else:
        logger.warning("Pas de depot Git ici : etape ignoree.")


@task(name="Installer les dependances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualite du code (flake8)")
def quality_code():
    run_cmd([sys.executable, "-m", "flake8", *CODE_FILES])


@task(name="Securite du code (bandit)")
def security_code():
    run_cmd([sys.executable, "-m", "bandit", "-ll", "-q", *CODE_FILES])


@task(name="Tests unitaires (pytest)")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


@task(name="Preparation des donnees")
def prepare_data_task():
    return mp.prepare_data(DATA_PATH, SCALER_PATH)


@task(name="Entrainement du modele")
def train_model_task(x_train, y_train):
    return mp.train_model(x_train, y_train)


@task(name="Sauvegarde du modele")
def save_model_task(model):
    mp.save_model(model, MODEL_PATH)


@task(name="Chargement du modele")
def load_model_task():
    return mp.load_model(MODEL_PATH)


@task(name="Evaluation du modele")
def evaluate_model_task(model, x_test, y_test):
    return mp.evaluate_model(model, x_test, y_test)


@task(name="Prediction")
def predict_task(x_test):
    predictions = mp.predict(x_test, MODEL_PATH)
    get_run_logger().info("Predictions (10 premieres) : %s", predictions[:10])
    return predictions


@task(name="Nettoyage")
def clean_task():
    """Supprime les fichiers generes (modele, scaler, caches)."""
    for name in ["model.joblib", "scaler.joblib"]:
        (PROJECT_DIR / name).unlink(missing_ok=True)
    for cache in PROJECT_DIR.glob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def code_steps():
    """Les 4 etapes de suivi du code, dans l'ordre."""
    format_code()
    quality_code()
    security_code()
    run_tests()


@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    sync_repo()
    install_dependencies()
    code_steps()


@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    predict_task(x_test)


@flow(name="all")
def all_flow():
    sync_repo()
    install_dependencies()
    code_steps()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


@flow(name="clean")
def clean_flow():
    clean_task()


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "install": install_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "clean": clean_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    cli_args = parser.parse_args()
    FLOWS[cli_args.flow]()
