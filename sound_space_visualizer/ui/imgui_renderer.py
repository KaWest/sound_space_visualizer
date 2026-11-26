"""moderngl renderer for imgui-bundle >= 1.92.

moderngl-window's bundled integration still uses the pre-1.92 font atlas API
(`get_tex_data_as_rgba32`), which no longer exists. This renderer implements the
new `RendererHasTextures` protocol (imgui creates/updates/destroys textures and
the backend mirrors them) and reuses moderngl-window's key mapping.
"""

from __future__ import annotations

import ctypes

import moderngl
from imgui_bundle import imgui
from imgui_bundle.python_backends import compute_fb_scale
from moderngl_window.integrations.imgui_bundle import ModernglWindowRenderer as _LegacyRenderer

VERTEX_SHADER = """
#version 330
uniform mat4 ProjMtx;
in vec2 Position;
in vec2 UV;
in vec4 Color;
out vec2 Frag_UV;
out vec4 Frag_Color;
void main() {
    Frag_UV = UV;
    Frag_Color = Color;
    gl_Position = ProjMtx * vec4(Position.xy, 0, 1);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform sampler2D Texture;
in vec2 Frag_UV;
in vec4 Frag_Color;
out vec4 Out_Color;
void main() { Out_Color = Frag_Color * texture(Texture, Frag_UV.st); }
"""


class ImguiRenderer:
    def __init__(self, wnd):
        self.wnd = wnd
        self.ctx: moderngl.Context = wnd.ctx
        self.io = imgui.get_io()
        self._textures: dict[int, moderngl.Texture] = {}

        io = self.io
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
        max_size = self.ctx.info["GL_MAX_TEXTURE_SIZE"]
        pio = imgui.get_platform_io()
        pio.renderer_texture_max_width = max_size
        pio.renderer_texture_max_height = max_size

        self._prog = self.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        self._prog["Texture"].value = 0
        self._vbo = self.ctx.buffer(reserve=imgui.VERTEX_SIZE * 65536, dynamic=True)
        self._ibo = self.ctx.buffer(reserve=imgui.INDEX_SIZE * 65536, dynamic=True)
        self._vao = self.ctx.vertex_array(
            self._prog,
            [(self._vbo, "2f 2f 4f1", "Position", "UV", "Color")],
            index_buffer=self._ibo,
            index_element_size=imgui.INDEX_SIZE,
        )
        _LegacyRenderer._init_key_maps(self)  # sets self.REVERSE_KEYMAP
        self.resize(*wnd.size)

    # --- textures (RendererHasTextures protocol) ---------------------------
    def _update_textures(self) -> None:
        for tex in imgui.get_platform_io().textures:
            if tex.status != imgui.ImTextureStatus.ok:
                self._update_texture(tex)

    def _update_texture(self, tex) -> None:
        status = tex.status
        if status == imgui.ImTextureStatus.want_create:
            pixels = tex.get_pixels_array()
            gl_tex = self.ctx.texture((tex.width, tex.height), 4, data=pixels.tobytes())
            gl_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            gl_tex.repeat_x = gl_tex.repeat_y = False
            self._textures[gl_tex.glo] = gl_tex
            tex.set_tex_id(gl_tex.glo)
            tex.status = imgui.ImTextureStatus.ok
        elif status == imgui.ImTextureStatus.want_updates:
            gl_tex = self._textures[tex.tex_id]
            full = tex.get_pixels_array().reshape(tex.height, tex.width, 4)
            for r in tex.updates:
                region = full[r.y:r.y + r.h, r.x:r.x + r.w].copy()
                gl_tex.write(region.tobytes(), viewport=(r.x, r.y, r.w, r.h))
            tex.status = imgui.ImTextureStatus.ok
        elif status == imgui.ImTextureStatus.want_destroy:
            gl_tex = self._textures.pop(tex.tex_id, None)
            if gl_tex is not None:
                gl_tex.release()
            tex.set_tex_id(0)
            tex.status = imgui.ImTextureStatus.destroyed

    # --- drawing -------------------------------------------------------
    def render(self, draw_data) -> None:
        self._update_textures()
        io = self.io
        dw, dh = io.display_size
        sx, sy = io.display_framebuffer_scale
        fb_w, fb_h = int(dw * sx), int(dh * sy)
        if fb_w == 0 or fb_h == 0:
            return
        self._prog["ProjMtx"].value = (
            2.0 / dw, 0.0, 0.0, 0.0,
            0.0, -2.0 / dh, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        )
        draw_data.scale_clip_rects(imgui.ImVec2(sx, sy))
        ctx = self.ctx
        ctx.viewport = (0, 0, fb_w, fb_h)
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_equation = moderngl.FUNC_ADD
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        for cl in draw_data.cmd_lists:
            vtx_bytes = cl.vtx_buffer.size() * imgui.VERTEX_SIZE
            idx_bytes = cl.idx_buffer.size() * imgui.INDEX_SIZE
            if vtx_bytes > self._vbo.size:
                self._vbo.orphan(vtx_bytes * 2)
            if idx_bytes > self._ibo.size:
                self._ibo.orphan(idx_bytes * 2)
            self._vbo.write((ctypes.c_byte * vtx_bytes).from_address(cl.vtx_buffer.data_address()))
            self._ibo.write((ctypes.c_byte * idx_bytes).from_address(cl.idx_buffer.data_address()))
            for cmd in cl.cmd_buffer:
                gl_tex = self._textures.get(cmd.tex_ref.get_tex_id())
                if gl_tex is None:
                    continue
                gl_tex.use(0)
                x, y, z, w = cmd.clip_rect.x, cmd.clip_rect.y, cmd.clip_rect.z, cmd.clip_rect.w
                if z <= x or w <= y:
                    continue
                ctx.scissor = int(x), int(fb_h - w), int(z - x), int(w - y)
                self._vao.render(moderngl.TRIANGLES, vertices=cmd.elem_count, first=cmd.idx_offset)
        ctx.scissor = None
        ctx.disable(moderngl.BLEND)

    # --- input (event-based imgui IO API) ------------------------------
    def resize(self, width: int, height: int) -> None:
        self.io.display_size = imgui.ImVec2(*self.wnd.size)
        self.io.display_framebuffer_scale = imgui.ImVec2(*compute_fb_scale(self.wnd.size, self.wnd.buffer_size))

    def key_event(self, key, action, modifiers) -> None:
        keys = self.wnd.keys
        self.io.add_key_event(imgui.Key.mod_shift, bool(modifiers.shift))
        self.io.add_key_event(imgui.Key.mod_ctrl, bool(modifiers.ctrl))
        self.io.add_key_event(imgui.Key.mod_alt, bool(modifiers.alt))
        if key in self.REVERSE_KEYMAP:
            self.io.add_key_event(self.REVERSE_KEYMAP[key], action == keys.ACTION_PRESS)

    def _button(self, button) -> int | None:
        m = self.wnd.mouse
        return {m.left: 0, m.right: 1, m.middle: 2}.get(button)

    def mouse_position_event(self, x, y, dx=0, dy=0) -> None:
        self.io.add_mouse_pos_event(float(x), float(y))

    def mouse_drag_event(self, x, y, dx=0, dy=0) -> None:
        self.io.add_mouse_pos_event(float(x), float(y))

    def mouse_press_event(self, x, y, button) -> None:
        self.io.add_mouse_pos_event(float(x), float(y))
        b = self._button(button)
        if b is not None:
            self.io.add_mouse_button_event(b, True)

    def mouse_release_event(self, x, y, button) -> None:
        self.io.add_mouse_pos_event(float(x), float(y))
        b = self._button(button)
        if b is not None:
            self.io.add_mouse_button_event(b, False)

    def mouse_scroll_event(self, x_offset, y_offset) -> None:
        self.io.add_mouse_wheel_event(float(x_offset), float(y_offset))

    def unicode_char_entered(self, char) -> None:
        self.io.add_input_character(ord(char))

    def shutdown(self) -> None:
        for t in self._textures.values():
            t.release()
        self._textures.clear()
