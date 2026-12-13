# Local Multi-Persona AI Assistant
THIS IS A JOKE AI MADE FOR THE LOVE OF THE GAME

<img width="1919" height="295" alt="Screenshot From 2026-12-13 13-56-53" src="https://github.com/user-attachments/assets/df96ad3a-89ef-4304-99fb-eb6613462825" />


## Features
* **Multiple Personality Modes:** Switch seamlessly between distinct character personas and practical assistants.
* **Persistent Memory:** Save custom facts about yourself that persist across sessions in a local `memory.json` file.
* **Sliding Context Window:** Automatically retains the last 12 messages for coherent conversations without overflowing VRAM/RAM.
* **100% Local & Private:** Runs entirely on your hardware after the initial model download.

## Available Modes

| Command | Persona / Role | Description |
| :--- | :--- | :--- |
| `/chat` | **Bakadere** (Default) | Clumsy, scatterbrained, energetic, and super affectionate best friend. |
| `/gun` | **Gandere** | Stubborn, grumpy, and easily flustered character who hides that they care. |
| `/intelligent` | **Kuudere** | Calm, analytical, dry-witted, and quietly perceptive. |
| `/code` | **Coding Assistant** | Sharp, practical developer helper with concise answers and low temperature. |

## Setup & Installation

### 1. Prerequisites
* **Python 3.9+**
* **Hardware:** At least **4GB of VRAM** (GPU) or **8GB of system RAM** (CPU). A CUDA-compatible GPU is recommended for fast responses.

### 2. Clone the Repository
```bash
git clone https://github.com/er2n9/Joke-Ai.git
cd Joke-Ai
```

### 3. Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
Run the following command to install all required packages:
```bash
pip install torch transformers accelerate
```
*(Optional: If you have an NVIDIA GPU, install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org) for much faster replies).*

### 5. Run the Assistant
```bash
cd ai && python jokeai.py
```
> **Note:** On the first run, the script will download `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) from Hugging Face.

## Commands
* `/chat` — Switch to Bakadere chat mode (resets current conversation history)
* `/gun` — Switch to Gandere mode (resets current conversation history)
* `/intelligent` — Switch to Kuudere mode (resets current conversation history)
* `/code` — Switch to coding assistant mode (resets current conversation history)
* `/remember <fact>` — Save a persistent fact to `memory.json` (e.g., `/remember My name is Alex`)
* `/memories` — List all saved facts
* `/forget` — Wipe all saved facts
* `/clear` — Clear chat history while keeping saved facts
* `exit` or `quit` — Close the program
