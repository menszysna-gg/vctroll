# vctroll

Lightweight real-time audio routing, voice distortion, background effect, and soundboard utility built with Python, `tkinter`, `numpy`, and `sounddevice`.

## Requirements

- Python 3.10+
- A virtual audio cable (such as [VB-Cable](https://vb-audio.com/Cable/)) to route processed audio into voice chat or games
- Dependencies listed in `requirements.txt`:
  - `numpy`
  - `sounddevice`
  - `miniaudio` (optional/recommended for `.mp3`, `.ogg`, `.flac`, and `.m4a` decoding; `.wav` works via Python's built-in `wave` module)

## Installation

1. Install a virtual audio cable from [https://vb-audio.com/Cable/](https://vb-audio.com/Cable/) and reboot if prompted.
2. Install Python dependencies:

```bash
pip install -r requirements.txt
