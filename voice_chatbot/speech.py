"""Speech recognition and text-to-speech services."""

import os
import tempfile
import wave
from typing import Optional

import pyaudio
import pyttsx3
import speech_recognition as sr


class SpeechService:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.recognizer = sr.Recognizer()
        
        # Audio stream fields
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.frames = []
        self.is_recording = False

    def speak(self, response: str) -> None:
        try:
            self.engine.say(response)
            self.engine.runAndWait()
        except Exception as exc:
            raise RuntimeError(f"Text-to-speech failed: {exc}") from exc

    def start_recording(self) -> None:
        """Start capturing audio stream."""
        self.is_recording = True
        self.frames = []
        try:
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=44100,
                input=True,
                frames_per_buffer=1024
            )
        except Exception as exc:
            self.is_recording = False
            raise RuntimeError(f"Microphone is not available: {exc}") from exc

    def record_chunk(self) -> None:
        """Read a single chunk from the stream. Should be called continuously."""
        if self.is_recording and self.stream:
            try:
                data = self.stream.read(1024, exception_on_overflow=False)
                self.frames.append(data)
            except Exception as e:
                print(f"DEBUG: Exception in record_chunk: {e}")

    def stop_recording(self) -> Optional[str]:
        """Stop capturing and transcribe the audio."""
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            
        if not self.frames:
            print("DEBUG: self.frames is empty!")
            return None

        print(f"DEBUG: Recorded {len(self.frames)} frames.")
        
        # Save frames to temporary wav
        temp_wav = tempfile.mktemp(suffix=".wav")
        try:
            wf = wave.open(temp_wav, 'wb')
            wf.setnchannels(1)
            wf.setsampwidth(self.p.get_sample_size(pyaudio.paInt16))
            wf.setframerate(44100)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            
            # Transcribe
            with sr.AudioFile(temp_wav) as source:
                audio = self.recognizer.record(source)
            text = self.recognizer.recognize_google(audio)
            print(f"You said: {text}")
            return text
            
        except sr.UnknownValueError:
            print("Sorry, I did not understand that.")
            return None
        except sr.RequestError:
            print("Sorry, the speech recognition service is unavailable.")
            return None
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except Exception:
                    pass

    def listen(self) -> Optional[str]:
        """Legacy blocking listen method for Streamlit compatibility."""
        with sr.Microphone() as source:
            print("Listening...")
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=15)
                text = self.recognizer.recognize_google(audio)
                print(f"You said: {text}")
                return text
            except sr.WaitTimeoutError:
                print("Listening timed out.")
                return None
            except sr.UnknownValueError:
                print("Sorry, I did not understand that.")
                return None
            except sr.RequestError:
                print("Sorry, the speech recognition service is unavailable.")
                return None

