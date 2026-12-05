# RL Pendulum Physics Environment

[![Smoke Tests](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment/actions/workflows/smoke.yml/badge.svg)](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment/actions/workflows/smoke.yml)
[![License: MIT](https://img.shields.io/github/license/HenningBeyer/RL_Pendulum_Physics_Environment?style=flat)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat&logo=python&logoColor=white)
![Plotly / Panel](https://img.shields.io/badge/viz-Plotly%20%2F%20Panel-3F4F75?style=flat)

This is a released package of a mathematically simulated pendulum that can be flexibly adapted for applying it as an RL environment. An advantage of this pendulum simulation is the flexibility of the parameter definition, *including the number of rods*, the rod masses, rod inertias, and more.

It is aimed to enable more flexible RL research on the difficult control problem of the cart-pendulum environment.

Best view [📒this notebook📒](https://drive.google.com/file/d/14xU5jiUNQYhsnEKenXVMwa_ODvL46T5Q/view?usp=drive_link) (.html file; 281 MB) and review the overall clean code to get all the information you need. 
Besides matplotlib animations and LaTeX math summaries, this package also supports rendering Plotly Animations, which are a lot faster to render for RL research, and easier to embed into [Panel](https://panel.holoviz.org/reference/index.html) UIs. Check out [✨this interactive animation✨](https://drive.google.com/file/d/1ywLrFLX14-ld-VDXogV7GVBhv1LdpwNM/view?usp=sharing) (.html file; 56 MB).

I also provide an unfinished Panel UI prototype of a planned RL experiment platform that could help others build flexible UIs for experiment configurations and applications. It is out of my scope to finish this properly; however, this could provide a lot of value for other researchers. Here is a [🎞video demonstration🎞](https://drive.google.com/file/d/1xNR0xIT6O0zWD6OTT-0PAvU9RL7nfIQx/view?usp=sharing) (.mkv file; watchable without download) of the current Panel UI implementation.

Credit: The very good math derivations of [this notebook](https://colab.research.google.com/drive/1tonlB7P0w4EZv2eC8PMP9zO-FzwBizb_) for the triple cart-pendulum were reused for this project and abstracted to an n-rodded cart-pendulum class.

## Example Gallery

### Matplotlib + Plotly Animations

https://github.com/user-attachments/assets/8322b6c5-8e26-4855-8ac1-86297436e2fe

https://github.com/user-attachments/assets/313f5685-c03e-49e9-bb92-6604d2eebe7d

### The Current UI
![image](https://github.com/user-attachments/assets/29710f87-80ed-43e3-8e9c-8da6c9ed4646)
![image](https://github.com/user-attachments/assets/fd33b6e1-ac0d-49c6-bebf-ebd3713e3d99)
![image](https://github.com/user-attachments/assets/c6382672-4b8a-45b5-9293-b4cf2dcb3500)
![image](https://github.com/user-attachments/assets/7c89c8be-cfe5-453d-8e5f-10a71c4f7551)

## Repository Structure

```text
RL_Pendulum_Physics_Environment/
├── rl_pendulum/
│   ├── envs/
│   │   ├── cart_pendulum/        # Self-contained n-rod cart-pendulum simulation & visualization
│   │   └── rl_cart_pendulum/     # WIP RL environment wrapper & feature-engineering pipeline
│   ├── ui/                       # Panel-based interactive experiment configuration UI prototype
│   └── utils/                    # Feature engineering, file I/O, and plotting helpers
├── UI.ipynb                      # Notebook entry point for the Panel UI
├── pyproject.toml                # Package metadata & optional [ui] dependencies
├── setup.py                      # Legacy setuptools compatibility shim
└── setup_commands.txt            # Detailed Conda / JupyterLab 4.1.5 + Panel setup notes
```

## Setup

### Quick Install

```bash
# Core physics simulation package
pip install -e .

# With optional Panel / Jupyter UI dependencies
pip install -e ".[ui]"
```

### Detailed Panel UI Setup

You generally have to follow the [setup_commands.txt](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment/blob/main/setup_commands.txt) to set up and launch the Panel UI. 

If you only want to run the RL pendulum in a notebook, it is recommended to only copy the self-contained directory [rl_pendulum/envs/cart_pendulum](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment/tree/main/rl_pendulum/envs/cart_pendulum), while leaving the other files. The other files won't be needed, and just give functionality to run the Panel UI.

🚧 Note that the [rl_pendulum/envs/rl_cart_pendulum](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment/tree/main/rl_pendulum/envs/rl_cart_pendulum) is not fully functional, but provides an extensive feature engineering pipeline. The JAX/Jumanji reimplementation using [Stoix](https://github.com/EdanToledo/Stoix) agents is available in [`Physics-Environments`](https://github.com/HenningBeyer/Physics-Environments).

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

