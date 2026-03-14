# Real-Time AI Vision and Voice Assistant

A real-time multimodal AI assistant that combines **voice input**, **webcam-based visual context**, **LLM reasoning**, and **text-to-speech output** in a desktop application. The system captures microphone audio and live video, transcribes user speech, sends both text and image context to an LLM, and returns spoken and text-based responses through an interactive Tkinter interface.

## Features

- Real-time webcam streaming with OpenCV
- Voice input using speech recognition
- Image-aware multimodal prompting
- Conversational memory with LangChain
- Text-to-speech audio responses
- Desktop UI built with Tkinter
- Mute/unmute and speech toggle controls
- Context-aware assistant responses using live visual input

## Tech Stack

- **Python**
- **OpenCV**
- **Tkinter**
- **OpenAI API**
- **LangChain**
- **SpeechRecognition**
- **PyAudio**
- **Pillow**

## Project Overview

This project demonstrates a multimodal AI assistant that can:
1. Capture live webcam frames
2. Listen to spoken user input
3. Convert speech to text
4. Send the text prompt and webcam image to an LLM
5. Generate a response with conversational context
6. Return the response in both text and speech form

## System Architecture

```text
Microphone + Webcam
        ↓
Speech Recognition + Image Capture
        ↓
Prompt + Image Input to LLM
        ↓
Response Generation with Chat History
        ↓
Tkinter UI + Text-to-Speech Output
