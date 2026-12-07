"""Text-to-Speech (TTS) voice alert module.

Desktop Testing:
    Uses ``pyttsx3`` inside a dedicated non-blocking background worker thread so
    that real-time video processing is never stalled while speech plays.

Android Production Integration:
    ``pyttsx3`` is for desktop testing ONLY and must NOT be used on Android.
    On React Native Android, implement ``TTSBackend`` or consume the JSON alert
    payloads via ``android.speech.tts.TextToSpeech`` (e.g., ``react-native-tts``),
    using ``TextToSpeech.QUEUE_FLUSH`` for priority-1 critical hazards and
    ``TextToSpeech.QUEUE_ADD`` for lower-priority alerts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import itertools
import logging
import queue
import threading
import time
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


class TTSBackend(ABC):
    """Abstract Text-to-Speech backend interface (Desktop / Android / Mock)."""

    @abstractmethod
    def speak(self, text: str, priority: int = 2) -> None:
        """Speak ``text`` synchronously within the TTS worker context."""

    @abstractmethod
    def stop(self) -> None:
        """Stop any currently playing speech and release backend resources."""


class Pyttsx3TTSBackend(TTSBackend):
    """Desktop TTS backend powered by ``pyttsx3`` (SAPI5 / NSSpeech / espeak).

    Note: On Windows, COM initialization requires ``pyttsx3.init()`` to be
    created and driven on the same worker thread that invokes ``speak()``.
    """

    def __init__(self, rate: int = 175, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = volume
        self._engine = None
        self._init_failed = False

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        if self._init_failed:
            return False
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            self._engine = engine
            return True
        except Exception as exc:
            logger.warning("pyttsx3 initialization failed (%s). Voice output disabled.", exc)
            self._init_failed = True
            return False

    def speak(self, text: str, priority: int = 2) -> None:
        if not self._ensure_engine():
            return
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as exc:
            logger.warning("pyttsx3 speak error: %s", exc)

    def stop(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None


class CallbackTTSBackend(TTSBackend):
    """Adapter backend for custom callbacks or React Native Android TTS bridges."""

    def __init__(self, callback: Callable[[str, int], None]) -> None:
        self.callback = callback

    def speak(self, text: str, priority: int = 2) -> None:
        self.callback(text, priority)

    def stop(self) -> None:
        return None


class RecordingTTSBackend(TTSBackend):
    """In-memory backend for unit tests and headless environments."""

    def __init__(self) -> None:
        self.spoken: List[tuple[str, int]] = []

    def speak(self, text: str, priority: int = 2) -> None:
        self.spoken.append((text, priority))

    def stop(self) -> None:
        return None


@dataclass(order=True)
class _QueuedUtterance:
    priority: int
    seq: int
    created_at: float = field(compare=False)
    message: str = field(compare=False)
    dedup_key: str = field(compare=False)


class VoiceAlertManager:
    """Non-blocking, priority-queued voice alert dispatcher.

    Features:
    - Enable/disable voice setting at runtime.
    - Single worker thread prevents overlapping speech.
    - Priority queue speaks critical hazards before lower-priority notices.
    - Drops stale alerts and avoids continuously repeating identical messages.
    """

    def __init__(
        self,
        enabled: bool = True,
        backend: Optional[TTSBackend] = None,
        min_repeat_interval: float = 3.5,
        max_queue_size: int = 5,
        max_utterance_age: float = 4.0,
        rate: int = 175,
    ) -> None:
        self._enabled = enabled
        self._backend: TTSBackend = backend or Pyttsx3TTSBackend(rate=rate)
        self.min_repeat_interval = min_repeat_interval
        self.max_queue_size = max_queue_size
        self.max_utterance_age = max_utterance_age

        self._queue: queue.PriorityQueue[_QueuedUtterance] = queue.PriorityQueue()
        self._seq_counter = itertools.count()
        self._lock = threading.Lock()
        self._last_spoken_at: dict[str, float] = {}
        self._queued_keys: set[str] = set()
        self._last_message: str = ""

        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if self._enabled:
            self.start()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def last_message(self) -> str:
        with self._lock:
            return self._last_message

    def start(self) -> None:
        """Start the background TTS worker thread if not already running."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="VoiceAlertWorker",
            daemon=True,
        )
        self._worker.start()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable voice output dynamically."""
        self._enabled = bool(enabled)
        if self._enabled:
            self.start()
        else:
            self.clear_queue()

    def clear_queue(self) -> None:
        """Discard any pending queued utterances."""
        with self._lock:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
            self._queued_keys.clear()

    def enqueue(
        self,
        message: str,
        priority: int = 2,
        dedup_key: Optional[str] = None,
    ) -> bool:
        """Queue a voice alert without blocking the caller.

        Args:
            message: Spoken warning text.
            priority: Integer priority (1 = critical/highest, 4 = lowest).
            dedup_key: Optional key to prevent duplicate consecutive alerts.

        Returns:
            ``True`` if the alert was queued, ``False`` if suppressed/disabled.
        """
        if not self._enabled or not message:
            return False

        key = dedup_key or message
        now = time.monotonic()

        with self._lock:
            last_time = self._last_spoken_at.get(key)
            if last_time is not None and (now - last_time) < self.min_repeat_interval:
                return False
            if key in self._queued_keys:
                return False
            if self._queue.qsize() >= self.max_queue_size and priority > 1:
                return False

            item = _QueuedUtterance(
                priority=int(priority),
                seq=next(self._seq_counter),
                created_at=now,
                message=message,
                dedup_key=key,
            )
            self._queued_keys.add(key)
            self._queue.put(item)
            return True

    def enqueue_alert(self, alert: dict) -> bool:
        """Convenience wrapper accepting an alert dict from ``src.alerts``."""
        return self.enqueue(
            message=alert.get("message", ""),
            priority=int(alert.get("priority", 3)),
            dedup_key=alert.get("dedup_key"),
        )

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                now = time.monotonic()
                with self._lock:
                    self._queued_keys.discard(item.dedup_key)

                if not self._enabled:
                    continue
                if (now - item.created_at) > self.max_utterance_age:
                    continue

                with self._lock:
                    self._last_spoken_at[item.dedup_key] = now
                    self._last_message = item.message

                self._backend.speak(item.message, priority=item.priority)
            finally:
                self._queue.task_done()

    def shutdown(self, timeout: float = 2.0) -> None:
        """Gracefully stop the voice worker and release TTS resources."""
        self._stop_event.set()
        self.clear_queue()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        self._backend.stop()

