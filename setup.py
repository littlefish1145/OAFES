from setuptools import setup, find_packages

setup(
    name="oafes",
    version="0.1.0",
    author="OAFES Team",
    description="Organic Artificial Field Evolution System",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "torchvision>=0.15.0",
        "matplotlib>=3.7.0",
        "efficient-kan>=0.1.0",
        "tqdm>=4.65.0",
    ],
)
