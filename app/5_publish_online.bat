@echo off
REM STEP 5 (optional): publishes the app online for free (Hugging Face static Space, permanent link).
REM The model runs in the visitor's browser. Run 2_prepare_model.bat first. You need a Hugging Face WRITE token.
call "%~dp0_activate.bat" || (pause & exit /b 1)
cd /d "%~dp0"
python -m pip install -q huggingface_hub onnx onnxruntime onnxscript
echo.
echo Making the browser version of the model (1-2 minutes) ...
python export_web.py || (pause & exit /b 1)
echo.
python publish_to_hf.py
pause
