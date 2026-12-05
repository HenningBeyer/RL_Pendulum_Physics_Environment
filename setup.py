from setuptools import find_packages, setup

setup(
    name="rl_pendulum",
    version="1.0.0",
    packages=find_packages(include=["rl_pendulum", "rl_pendulum.*"]),
    python_requires=">=3.9.0",
)