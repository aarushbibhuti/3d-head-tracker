import pygame
from pygame.locals import *
import moderngl
import glm
import numpy as np
import os

class SceneRenderer:
    def __init__(self, width=1280, height=720):
        # 1. Initialize Pygame core display drivers
        pygame.init()
        
        info = pygame.display.Info()
        self.width = info.current_w
        self.height = info.current_h

        flags = OPENGL | DOUBLEBUF | NOFRAME
        pygame.display.set_mode((self.width, self.height), flags)
        pygame.display.set_caption("3D Portal Box")

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)

        # 2. GLSL Shaders that handle BOTH wireframe lines AND image textures
        self.program = self.ctx.program(
            vertex_shader='''
                #version 330
                in vec3 in_position;
                in vec2 in_texcoord;
                
                uniform mat4 m_proj;
                uniform mat4 m_view;
                
                out vec2 v_texcoord;
                
                void main() {
                    gl_Position = m_proj * m_view * vec4(in_position, 1.0);
                    v_texcoord = in_texcoord;
                }
            ''',
            fragment_shader='''
                #version 330
                uniform sampler2D u_texture;
                uniform bool u_use_texture;
                
                in vec2 v_texcoord;
                out vec4 fragColor;
                
                void main() {
                    if (u_use_texture) {
                        fragColor = texture(u_texture, v_texcoord);
                    } else {
                        fragColor = vec4(0.0, 1.0, 0.5, 1.0); // Neon cyan lines
                    }
                }
            '''
        )

        # 3. Load the background image texture onto the GPU
        self.texture = self._load_texture("img/background.jpg")

        # 4. Generate the 3D structures
        self.line_vbo, self.line_vao = self._build_3d_box()
        self.img_vbo, self.img_vao = self._build_back_wall_image()

    def _load_texture(self, filename):
        """Loads a local image file and converts it into a GPU texture"""
        if not os.path.exists(filename):
            # Fallback: create a small blank white texture if image is missing
            print(f"Warning: '{filename}' not found. Using fallback blank canvas.")
            surf = pygame.Surface((128, 128))
            surf.fill((40, 40, 60))
        else:
            surf = pygame.image.load(filename).convert()
            
        # OpenGL textures read from bottom-to-top, so we flip it vertically
        surf = pygame.transform.flip(surf, False, True)
        
        # Convert image data into binary bytes
        img_data = pygame.image.tostring(surf, "RGB")
        tex = self.ctx.texture(surf.get_size(), 3, img_data)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return tex

    def _build_3d_box(self):
        """Generates the wireframe outer tunnel lines"""
        lines = []
        w, h, depth = 15.0, 10.0, -40.0

        # Long outer corner rails
        lines.extend([-w, -h, 0,  -w, -h, depth]) 
        lines.extend([ w, -h, 0,   w, -h, depth]) 
        lines.extend([-w,  h, 0,  -w,  h, depth]) 
        lines.extend([ w,  h, 0,   w,  h, depth]) 

        # Tunnel sectional rings
        for z_slice in [0.0, -10.0, -20.0, -30.0, depth]:
            lines.extend([-w, -h, z_slice,  w, -h, z_slice])
            lines.extend([-w,  h, z_slice,  w,  h, z_slice])
            lines.extend([-w, -h, z_slice, -w,  h, z_slice])
            lines.extend([ w, -h, z_slice,  w,  h, z_slice])

        vertex_data = np.array(lines, dtype='f4')
        vbo = self.ctx.buffer(vertex_data.tobytes())
        
        # Line vertex array doesn't use textures, so we only pass positions
        vao = self.ctx.simple_vertex_array(self.program, vbo, 'in_position')
        return vbo, vao

    def _build_back_wall_image(self):
        """Generates a 3D flat square sitting perfectly at the back wall (Z = -40)"""
        w, h, depth = 15.0, 10.0, -40.0

        # Data structure layout: X, Y, Z (3D space) and then U, V (2D texture map coordinates)
        # We build two triangles back-to-back to make a solid rectangle quad
        quad_vertices = np.array([
            # Triangle 1
            -w, -h, depth,   0.0, 0.0, # Bottom Left
             w, -h, depth,   1.0, 0.0, # Bottom Right
            -w,  h, depth,   0.0, 1.0, # Top Left
            
            # Triangle 2
             w, -h, depth,   1.0, 0.0, # Bottom Right
             w,  h, depth,   1.0, 1.0, # Top Right
            -w,  h, depth,   0.0, 1.0, # Top Left
        ], dtype='f4')

        vbo = self.ctx.buffer(quad_vertices.tobytes())
        
        # Bind BOTH 'in_position' (first 3 floats) and 'in_texcoord' (next 2 floats)
        vao = self.ctx.vertex_array(
            self.program,
            [(vbo, '3f 2f', 'in_position', 'in_texcoord')]
        )
        return vbo, vao

    def render_frame(self, head_x, head_y, head_z):
        """Calculates perspective matrices and draws the full 3D environment"""
        self.ctx.clear(0.05, 0.05, 0.07, 1.0)

        # 1. View Matrix mapping camera straight to your moving eyes
        eye = glm.vec3(head_x, head_y, head_z)
        target = glm.vec3(head_x, head_y, -100.0) 
        up = glm.vec3(0.0, 1.0, 0.0)
        m_view = glm.lookAt(eye, target, up)

        # 2. Asymmetric Frustum Projection Matrix 
        screen_w, screen_h = 15.0, 10.0  
        near, far = 1.0, 200.0
        ratio = near / head_z 

        left   = (-screen_w - head_x) * ratio
        right  = (screen_w - head_x) * ratio
        bottom = (-screen_h - head_y) * ratio
        top    = (screen_h - head_y) * ratio

        m_proj = glm.frustum(left, right, bottom, top, near, far)

        # Upload our core matrices to the GPU Shaders
        self.program['m_view'].write(m_view)
        self.program['m_proj'].write(m_proj)

        # -------------------------------------------------------------
        # PASS 1: Draw the Back Wall Image Texture
        # -------------------------------------------------------------
        self.program['u_use_texture'].value = True
        self.texture.use(location=0)
        self.program['u_texture'].value = 0
        self.img_vao.render(moderngl.TRIANGLES)

        # -------------------------------------------------------------
        # PASS 2: Overlay the Neon Tunnel Wireframe lines on top
        # -------------------------------------------------------------
        self.program['u_use_texture'].value = False
        self.line_vao.render(moderngl.LINES)