@echo off
rem Trail tracking demo launcher: picks the Python 3.12 that has torch/SB3 and the bundled
rem OpenCV / onnxruntime / pyrealsense2 folders. Usage:  demo.bat --list | demo.bat sim | demo.bat realsense --bottom SERIAL
set "ROOT=%~dp0"
set "PY=C:\Users\user\AppData\Local\Python\pythoncore-3.12-64\python.exe"
set "PYTHONPATH=%ROOT%.notebook-opencv4;%ROOT%trail_rgbd_kit;%ROOT%.notebook-deps"
set "PYTHONWARNINGS=ignore"
set "PYTHONIOENCODING=utf-8"
pushd "%ROOT%trail_rgbd_kit"
"%PY%" demo_realsense.py %*
popd
