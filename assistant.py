import tkinter as tk
from tkinter.scrolledtext import ScrolledText
from PIL import Image, ImageTk

import cv2
import base64
from threading import Thread, Lock
import openai
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.messages import SystemMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from speech_recognition import Recognizer, Microphone, UnknownValueError
from pyaudio import PyAudio, paInt16

# Set your OpenAI API key
openai.api_key = "YOUR KEY"

# --- Webcam Stream Class ---
class WebcamStream:
    def __init__(self, video_source=0):
        self.stream = cv2.VideoCapture(video_source)
        # Set resolution to 640x480
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ret, self.frame = self.stream.read()
        self.running = False
        self.lock = Lock()

    def start(self):
        if self.running:
            return self
        self.running = True
        self.thread = Thread(target=self.update)
        self.thread.start()
        return self

    def update(self):
        while self.running:
            ret, frame = self.stream.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self, encode=False):
        with self.lock:
            frame_copy = self.frame.copy()
        if encode:
            ret, buffer = cv2.imencode(".jpeg", frame_copy)
            if ret:
                return base64.b64encode(buffer)
        return frame_copy

    def stop(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join()
        self.stream.release()

# --- Assistant Class ---
class Assistant:
    def __init__(self, model, ui_callback):
        self.ui_callback = ui_callback  # Function to update the UI chat log
        self.muted = False  # Flag to control TTS output
        self.chain = self._create_inference_chain(model)

    def answer(self, prompt, image):
        if not prompt:
            return
        # Log user's prompt
        self.ui_callback(f"User: {prompt}")
        try:
            response = self.chain.invoke(
                {"prompt": prompt, "image_base64": image.decode()},
                config={"configurable": {"session_id": "unused"}},
            ).strip()
        except Exception as e:
            response = f"Error: {e}"
        # Log assistant's response
        self.ui_callback(f"Assistant: {response}")
        # Only play TTS if not muted
        if not self.muted:
            self._tts(response)

    def _tts(self, response):
        try:
            player = PyAudio().open(format=paInt16, channels=1, rate=24000, output=True)
            with openai.audio.speech.with_streaming_response.create(
                    model="tts-1",
                    voice="alloy",
                    response_format="pcm",
                    input=response,
            ) as stream:
                for chunk in stream.iter_bytes(chunk_size=1024):
                    player.write(chunk)
            player.stop_stream()
            player.close()
        except Exception as e:
            self.ui_callback(f"TTS Error: {e}")

    def _create_inference_chain(self, model):
        SYSTEM_PROMPT = (
            "You are a witty assistant that will use the chat history and the image provided "
            "by the user to answer its questions. Your job is to answer questions concisely "
            "and with personality."
        )
        prompt_template = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                (
                    "human",
                    [
                        {"type": "text", "text": "{prompt}"},
                        {"type": "image_url", "image_url": "data:image/jpeg;base64,{image_base64}"},
                    ],
                ),
            ]
        )
        chain = prompt_template | model | StrOutputParser()
        chat_message_history = ChatMessageHistory()
        return RunnableWithMessageHistory(
            chain,
            lambda _: chat_message_history,
            input_messages_key="prompt",
            history_messages_key="chat_history",
        )

# --- Tkinter-based UI ---
class AssistantUI:
    def __init__(self, root, model):
        self.root = root
        self.root.title("Assistant UI")

        # Flags for mute and speech recognition
        self.is_muted = False
        self.speech_enabled = True

        # Webcam canvas (matching 640x480 resolution)
        self.canvas = tk.Canvas(root, width=640, height=480)
        self.canvas.pack()

        # Chat log widget
        self.chat_log = tk.scrolledtext.ScrolledText(root, height=10, state="disabled")
        self.chat_log.pack(fill=tk.BOTH, expand=True)

        # Control buttons frame
        self.btn_frame = tk.Frame(root)
        self.btn_frame.pack(pady=5)

        # Mute toggle button
        self.btn_mute = tk.Button(self.btn_frame, text="Mute", width=10, command=self.toggle_mute)
        self.btn_mute.grid(row=0, column=0, padx=5)

        # Speech toggle button
        self.btn_speech = tk.Button(self.btn_frame, text="Speech Off", width=10, command=self.toggle_speech)
        self.btn_speech.grid(row=0, column=1, padx=5)

        # Quit button
        self.btn_quit = tk.Button(self.btn_frame, text="Quit", width=10, command=self.quit)
        self.btn_quit.grid(row=0, column=2, padx=5)

        # Start webcam stream
        self.webcam_stream = WebcamStream().start()

        # Create the assistant and pass the UI callback for chat updates.
        self.assistant = Assistant(model, self.thread_safe_update_chat)

        # Start video updates.
        self.update_video()

        # Set up recognizer and microphone.
        self.recognizer = Recognizer()
        self.microphone = Microphone()
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)

        # Start background listening for speech.
        self.stop_listening = self.recognizer.listen_in_background(
            self.microphone, self.audio_callback
        )

    def update_video(self):
        # Read frame from the webcam
        frame = self.webcam_stream.read()
        # Convert color format for PIL
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2image)
        # Resize image to fit canvas dimensions (640x480) using LANCZOS resampling
        pil_image = pil_image.resize((640, 480), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=pil_image)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.canvas.imgtk = imgtk  # Keep a reference to avoid garbage collection.
        self.root.after(30, self.update_video)

    def update_chat(self, message):
        self.chat_log.configure(state="normal")
        self.chat_log.insert(tk.END, message + "\n")
        self.chat_log.configure(state="disabled")
        self.chat_log.see(tk.END)

    def thread_safe_update_chat(self, message):
        self.root.after(0, lambda: self.update_chat(message))

    def audio_callback(self, recognizer, audio):
        try:
            prompt = recognizer.recognize_whisper(audio, model="base", language="english")
            self.assistant.answer(prompt, self.webcam_stream.read(encode=True))
        except openai.RateLimitError:
            self.thread_safe_update_chat("Error: Rate limit exceeded. Check your API quota.")
        except UnknownValueError:
            self.thread_safe_update_chat("Error: Could not process audio.")
        except Exception as e:
            self.thread_safe_update_chat(f"Audio Error: {e}")

    def toggle_mute(self):
        # Toggle the mute flag.
        self.is_muted = not self.is_muted
        self.assistant.muted = self.is_muted
        self.btn_mute.config(text="Unmute" if self.is_muted else "Mute")
        self.thread_safe_update_chat("Assistant muted." if self.is_muted else "Assistant unmuted.")

    def toggle_speech(self):
        # Toggle background speech recognition.
        if self.speech_enabled:
            if self.stop_listening:
                self.stop_listening(wait_for_stop=False)
            self.speech_enabled = False
            self.btn_speech.config(text="Speech On")
            self.thread_safe_update_chat("Speech recognition disabled.")
        else:
            self.stop_listening = self.recognizer.listen_in_background(
                self.microphone, self.audio_callback
            )
            self.speech_enabled = True
            self.btn_speech.config(text="Speech Off")
            self.thread_safe_update_chat("Speech recognition enabled.")

    def quit(self):
        self.webcam_stream.stop()
        if self.stop_listening:
            self.stop_listening(wait_for_stop=False)
        self.root.destroy()

# --- Main Execution ---
if __name__ == "__main__":
    model = ChatOpenAI(model="gpt-4o", openai_api_key="YOUR KEY")
    root = tk.Tk()
    app = AssistantUI(root, model)
    root.mainloop()