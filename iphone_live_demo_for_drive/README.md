# Live HAR with an iPhone and Windows laptop

This uses the trained UCI-HAR checkpoint exported from your own Colab project. The iPhone supplies motion sensors over Wi-Fi. The laptop makes predictions and displays them in a browser.

## 1. Export your trained model

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Upload notebook** and select `export_model_colab.ipynb` from this folder.
3. Run its single cell. Allow access to Google Drive when asked.
4. It downloads `har_live_bundle.pt`. Put that file in this folder, beside `live_predict.py` and `run_live.bat`.

The default is your `proposed_full` UCI-HAR model, seed 42. You can change MODEL to `cnn`, `proposed_base` or `proposed_multiscale` before running the cell. Export again to switch models.

## 2. Start the laptop

1. Install 64-bit Python 3.11 from [python.org](https://www.python.org/downloads/) if Python is not installed. Include the Python launcher during installation.
2. Double-click `run_live.bat`. The first launch installs the required packages and may take several minutes.
3. Keep the window open. The prediction page opens at `http://localhost:8000`.
4. Open Windows PowerShell, enter `ipconfig`, and find the **IPv4 Address** under the Wi-Fi adapter. If connected by Ethernet, use the active Ethernet adapter address instead.

## 3. Connect the iPhone

1. Install [Sensor Logger](https://apps.apple.com/us/app/sensor-logger/id1531582925) on your iPhone. Connect the phone and laptop to the same local network.
2. In Sensor Logger settings, enable **Standardise Units & Frames**. Enable **Accelerometer**, **Gravity** and **Gyroscope** on the Logger page. Set a sensor rate of 50 Hz or higher if available.
3. Open the gear icon on the Logger page, enable **HTTP Push**, and enter `http://YOUR-LAPTOP-IP:8000/data`. Replace YOUR-LAPTOP-IP with the IPv4 address from step 2, for example `http://192.168.1.25:8000/data`.
4. Use **Test Push**. A 200 response means the laptop received the test. Start a session in Sensor Logger to stream live. The app calls this a recording session. If available, **Skip Writing** avoids saving a local recording.
5. Carry the phone upright near your waist, in a stable position. Wait a few seconds for the first prediction, then try walking, sitting, standing, or using stairs. Keep the phone orientation consistent.

If Test Push fails, check that both devices are on the same network and that iPhone local-network access is allowed. Some guest and university Wi-Fi networks prevent devices from connecting to each other. Try a private home network. HTTP Push availability may depend on the app version or purchase.

## What to expect

The page updates approximately every 1.28 seconds after a 2.56-second window is available, plus the app's batching delay. The six UCI-HAR classes are walking, walking upstairs, walking downstairs, sitting, standing and laying. Running is not a class in this model. Confidence is a model score and may be unreliable.

The live adapter approximates UCI-HAR body and total acceleration from iPhone user acceleration and gravity, converts acceleration to g, and resamples to 50 Hz. UCI-HAR was collected on a different phone with different processing and placement. Accuracy in real life may be lower than the reported benchmark. Validate with your own movements before relying on predictions.

The laptop processes the incoming data in memory and does not save sensor recordings. The local receiver accepts data on port 8000 while it runs. Use a trusted local network and close the window when finished. Press Ctrl+C in the launcher window to stop.

## Files

- `live_predict.py` receives the stream and runs inference.
- `models/` contains the same model definitions used in training.
- `export_model_colab.ipynb` exports the trained weights and normalization.
- `run_live.bat` starts the laptop application.

Sensor Logger documentation: [HTTP Push](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/PUSHING.md), [units](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/UNITS.md), [coordinate conventions](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/CROSSPLATFORM.md).
