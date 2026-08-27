from setuptools import find_packages, setup


setup(
    name="moecomm",
    version="0.1.0",
    description="DySHARP logical multi-GPU MoE simulator",
    url="https://arxiv.org/abs/2605.05607",
    author="MoEComm reconstruction contributors",
    author_email="noreply@invalid.example",
    packages=find_packages(),
    python_requires=">=3.6",
    entry_points={"console_scripts": ["moecomm=moecomm.cli:main"]},
)
