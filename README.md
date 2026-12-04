# Chart to Text

The local page takes one PNG or JPEG and shows the chart beside its takeaway and data table. Printed values and axis estimates have distinct readability labels. Values the notebook cannot read or estimate have empty cells in the table and CSV.

## Set up Python on Windows

Use 64-bit Python 3.12 in a project virtual environment. ONNX Runtime, which RapidOCR uses, has Windows wheels for Python 3.12. If pip reports `No matching distribution found for onnxruntime` under Python 3.15, run the commands below from the project directory. [ONNX Runtime release files](https://pypi.org/project/onnxruntime/1.32.0/#files)

```powershell
py install 3.12
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
```

Skip `py install 3.12` if that version is already installed. If you have an existing `.venv` created with another Python version, use a fresh directory such as `.venv312` and substitute that name in the commands below.

## Run with the notebook model

This option requires an NVIDIA GPU and CUDA-enabled PyTorch and torchvision. Choose the install command for your OS and CUDA version and replace its `pip` or `pip3` with `.\.venv\Scripts\python.exe -m pip` on Windows. [PyTorch installation page](https://pytorch.org/get-started/locally/)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Upload a screenshot and select **Bar/column** or **Line**, or choose **Try an example** to analyze the fictional orders chart. The first model request downloads and loads `Qwen/Qwen3-VL-2B-Instruct` if it is absent from the local Hugging Face cache. Later requests reuse the loaded model. Use `--model-id` for a different Qwen3-VL checkpoint or local checkpoint folder and `--load-in-4bit` for the notebook's optional bitsandbytes path.

For the optional 4-bit GPU mode, first run `.\.venv\Scripts\python.exe -m pip install "bitsandbytes>=0.46,<1"`. The app reports the missing dependency or model when it cannot load Qwen. The notebook's OCR and axis estimates are available when the visible chart supports them.

## Run locally with a CPU

Install [llama.cpp](https://github.com/ggml-org/llama.cpp/releases). Start the [official quantized Qwen 2B checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) on loopback.

```powershell
llama-server -hf Qwen/Qwen3-VL-2B-Instruct-GGUF:Q4_K_M --host 127.0.0.1 --port 8080
```

In another terminal, launch the page.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --llama-url http://127.0.0.1:8080
```

The CPU option uses quantized weights and can produce different transcriptions. Both launches use the notebook's prompts, screenshot decoding, JSON validation and retry, RapidOCR verification, axis estimation, and description code in `chart_pipeline.py`. The app and optional model server listen on loopback.

### Use the prepared Windows test runtime

If the temporary verification files are still on this machine, run these commands from the project directory in separate PowerShell terminals.

```powershell
$chartRuntime = Join-Path ([System.IO.Path]::GetTempPath()) 'malto-chart-to-text-tools'
& (Join-Path $chartRuntime 'llama/llama-server.exe') -m (Join-Path $chartRuntime 'Qwen3VL-2B-Instruct-Q4_K_M.gguf') --mmproj (Join-Path $chartRuntime 'vision-alternate.gguf') --host 127.0.0.1 --port 8080 -ngl 0 -c 4096 -t 3 -np 1 --no-warmup
```

```powershell
$chartRuntime = Join-Path ([System.IO.Path]::GetTempPath()) 'malto-chart-to-text-tools'
& (Join-Path $chartRuntime 'python.exe') -B -c "import sys; sys.path.insert(0, '.'); from app import main; main()" --llama-url http://127.0.0.1:8080
```

## What passed locally

The browser tests used live Qwen3-VL-2B-Instruct GGUF with Q4_K_M weights and the Q8_0 vision encoder. The notebook and app matched when processing the same model replies for each upload.

| Browser check | Result |
| --- | --- |
| Uploaded bar chart (PNG) | Read all 3 printed values. The CSV matched the table. |
| Uploaded line chart (JPEG) | Read all 5 printed values and described the rise and fall. The CSV matched the table. |
| Masked value with no usable scale | Displayed the uncertainty and left February blank on screen and in the CSV. |
| Invalid PNG | Displayed an error and kept the upload usable. |
| Try an example | Called the model and labeled the chart and result as fictional. |
| Keyboard and layout | Tabbing reached the controls. The desktop cards sat side by side and stacked on mobile. |

The default launcher reported the missing `torch` dependency and displayed axis estimates with a model note. The CUDA checkpoint path remains unverified locally.
