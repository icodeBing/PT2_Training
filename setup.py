"""Install the standalone PT2 AMP training package."""

from setuptools import find_packages, setup

setup(
    name="amp-mjlab-pt2",
    version="0.1.0",
    description="Independent PT2 gait, rough-gait, and stair AMP tasks",
    python_requires=">=3.10,<3.14",
    packages=find_packages(include=("src", "src.*", "rsl_rl", "rsl_rl.*")),
    include_package_data=True,
    install_requires=[
        "mjlab==1.2.0",
        "tensorboard>=2.20.0",
        "GitPython",
        "numpy",
        "onnx",
        "onnxscript>=0.5.4",
        "opencv-python-headless",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "tqdm",
        "wandb",
    ],
)
