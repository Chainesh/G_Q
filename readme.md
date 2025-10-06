# GQN Experimentation Guide

This guide provides instructions to set up and run the GDQN experiments.

## Prerequisites

Ensure you have Python installed on your system. It's recommended to use Python 3.10.12 or higher.

## Setup Instructions

1. **Create a Python Virtual Environment**  
    Run the following commands to create and activate a virtual environment:
    ```bash
    python3 -m venv gdqn_env
    source gdqn_env/bin/activate
    ```

2. **Install Dependencies**  
    Install the required Python packages by running:
    ```bash
    pip install -r requirements.txt
    ```

3. **Run the Experiments**  
    Execute the following command to start the experiments:
    ```bash
    python3 gqn_lunar.py
    python3 gqn_atari.py
    ```

## Notes

- Activate the virtual environment before running any scripts:
  ```bash
  source gdqn_env/bin/activate
  ```

## Troubleshooting

If you encounter any issues, ensure your Python version and dependencies are correctly installed.
