from pathlib import Path
import subprocess
import sys

from prefect import flow, task


@task
def generate() -> None:
    subprocess.run([sys.executable, "generate_data.py"], check=True)


@task
def train_models() -> None:
    subprocess.run([sys.executable, "train.py"], check=True)


@flow(name="compressor-mlops")
def compressor_pipeline() -> None:
    generate()
    train_models()


if __name__ == "__main__":
    compressor_pipeline()
