"""Owns the scenes, the active selection and crossfades between them."""

from __future__ import annotations

from ..audio.analyzer import AudioFeatures
from ..render.post import PostProcessor, RenderSettings
from .base import Scene


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class SceneManager:
    def __init__(self, scenes: list[Scene], post: PostProcessor, settings: RenderSettings):
        self.scenes = scenes
        self.post = post
        self.settings = settings
        self.active = 0
        self.previous: int | None = None
        self._t = 0.0

    @property
    def current(self) -> Scene:
        return self.scenes[self.active]

    @property
    def transitioning(self) -> bool:
        return self.previous is not None

    def switch(self, index: int) -> None:
        if not 0 <= index < len(self.scenes) or index == self.active:
            return
        if self.previous == index:
            # Reverse a transition in progress instead of popping.
            self._t = max(self.settings.crossfade_seconds - self._t, 0.0)
        else:
            self._t = 0.0
        self.previous = self.active
        self.active = index

    def update(self, dt: float, audio: AudioFeatures) -> None:
        self.current.update(dt, audio)
        if self.previous is not None:
            self.scenes[self.previous].update(dt, audio)
            self._t += dt
            if self._t >= self.settings.crossfade_seconds:
                self.previous = None

    def render(self) -> float:
        """Render into the post-processor's HDR targets. Returns the A/B mix factor."""
        post = self.post
        if self.previous is None:
            self._render_into(self.current, post.scene_a.fbo)
            return 0.0
        self._render_into(self.scenes[self.previous], post.scene_a.fbo)
        self._render_into(self.current, post.scene_b.fbo)
        return _smoothstep(self._t / max(self.settings.crossfade_seconds, 1e-3))

    def _render_into(self, scene: Scene, fbo) -> None:
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        scene.render(fbo)

    def release(self) -> None:
        for s in self.scenes:
            s.release()
