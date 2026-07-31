# 🚀 Ollama Performance Benchmark Web UI

A modern, interactive web interface for benchmarking local LLMs running via **Ollama**. This tool allows you to measure performance metrics like TTFT (Time to First Token), generation speed, and prompt processing speed, with support for comparative testing across different context window sizes.

## ✨ Features

- **Interactive Model Selection**: Automatically detects and lists all models available in your local Ollami instance.
- **Comparative Benchmarking**: Test how different `num_ctx` (context window) settings affect performance by entering multiple values (e.g., `4096 8192 16384`).
- **Real-time Dashboard**: Visual metrics cards for instant viewing of latency and throughput.
- **Automatic Archiving**: All benchmark results are automatically saved as timestamped JSON files in the `results/` directory for historical analysis.
- **Modern UI**: A clean, responsive interface with built-in support for **Dark/Light mode** (via Streamlit).
- **Detailed Analysis**: Expandable raw data view to inspect every metric returned by the Ollama API.

## 🛠️ Prerequisites

- **Python 3.8+**
- **Ollama** installed and running (`ollama serve`)
- A local model already pulled (e.g., `ollama pull llama3`)

## 🚀 Installation & Running

1. **Clone or download** this repository to your local machine.

2. **Install the required dependencies**:
   ```bash
   pip install streamlit ollama pandas
   ```

3. **Launch the application**:
   ```bash
   streamlit run web_bench_impl.py
   ```

4. **Access the UI**:
   Open your browser and navigate to `http://localhost:8501`.

## 📖 How to Use

1. **Select a Model**: Use the dropdown menu in the sidebar to pick an installed Ollama model.
2. **Configure the Prompt**: Edit the text area in the sidebar with the prompt you want to use for the benchmark.
3. **(Optional) Comparative Mode**: In the "Mode Comparatif" section, enter space-separated integers representing context sizes (e.g., `4096 8192`). If left empty, a single test with the model's default context will run.
4. **Run Benchmark**: Click the **"Lancer le Benchmark"** button.
5. **Review Results**: Watch the progress bar and view the generated metrics dashboard. Your results are automatically saved in the `results/` folder.

## 📁 Project Structure

- `web_bench_impl.py`: The main Streamlit application.
- `results/`: (Auto-generated) Contains all historical benchmark data in `.json` format.
- `README.md`: Documentation for the project.

## 📄 License

This project is open source and available under the Apache-2.0 License.
