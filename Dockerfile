# Use slim Python image (lightweight)
FROM python:3.11-slim

# Set working directory
WORKDIR /app

## OpenCV headless still needs these system libraries on the slim image.
## libgl1 is the current Debian package name (libgl1-mesa-glx was the old one).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

## Streamlit/app.py is the real app. Models/app.py was a duplicate and was removed.
## In the image the app is /app/app.py, and inference.py must sit beside it.
COPY Streamlit/app.py app.py
COPY Streamlit/inference.py inference.py
COPY Models Models
COPY ["Test Images", "Test Images"]
## synthetic_images/ is not in this repo, so it is not copied. The app warns
## if that folder is missing instead of failing the image build.

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableCORS=false"]
