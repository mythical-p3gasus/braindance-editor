"""OpenGL point renderer with a NumPy/pygame software fallback."""
import numpy as np
import pygame
from geometry import layer_colors
from depth_palette import palette_rgb
from particles import ParticleView, display_points, background_rgb, splat_image

VERT='''#version 330
in vec3 pos; in vec3 rgb; in float distance0;
uniform mat4 mvp; uniform float size; uniform int layer;
uniform sampler2D depth_palette;
uniform float density, drift, anim_time, splash, max_size;
uint hash32(uint x){
 x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u;
 x *= 0x846ca68bu; x ^= x >> 16u; return x;
}
float rand01(uint salt){ return float(hash32(uint(gl_VertexID)^salt)>>8u)/16777216.; }
out vec3 color;
vec3 ramp(float t, vec3 a, vec3 b, vec3 c, vec3 d, vec3 e){
 float k=clamp(t,0.,1.)*4.;
 if(k<1.)return mix(a,b,k); if(k<2.)return mix(b,c,k-1.);
 if(k<3.)return mix(c,d,k-2.); return mix(d,e,k-3.); }
void main(){
 vec3 p=pos;
   if(rand01(0x9e3779b9u)>=density){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=1.;color=vec3(0.);return;}
   if(splash>0. || drift>0.){
     float a=rand01(0x1234u), b=rand01(0x2345u), c=rand01(0x3456u);
     p+=(vec3(a,b,c)*2.-1.)*(splash*.85);
     float flow=(.5+.5*sin(anim_time*.65+a*6.2831853))*smoothstep(0.,.8,pos.x)*drift;
     p+=flow*vec3(.4+.6*b,(c-.5)*.5,(a-.5)*.5);
   }
 gl_Position=mvp*vec4(p,1.);
 gl_PointSize=clamp(size*clamp(distance0/max(.04,gl_Position.w),.45,3.5),1.,max_size);
 float t=clamp((8.-distance0)/7.35,0.,1.);
 color=rgb;
 if(layer==1)color=texelFetch(depth_palette,ivec2(int(floor(t*255.+.5)),0),0).rgb;
 if(layer==2){ t=clamp(.65*t+.35*dot(rgb,vec3(.299,.587,.114)),0.,1.);
 color=ramp(t,vec3(.025,.11,.22),vec3(.035,.35,.58),vec3(.39,.27,.65),vec3(.95,.38,.63),vec3(1.,.83,.12)); }
}'''
FRAG='''#version 330
in vec3 color; out vec4 frag;
uniform int square_points;
void main(){
 vec2 q=abs(gl_PointCoord-vec2(.5))*2.;
 float r=square_points==1 ? max(q.x,q.y) : length(q);
 if(r>1.) discard;
 float alpha=1.-smoothstep(.60,1.,r);
 frag=vec4(color,alpha);
}'''
QUAD_VERT='''#version 330
in vec2 p; out vec2 uv;
void main(){gl_Position=vec4(p,0.,1.);uv=vec2((p.x+1.)*.5,(1.-p.y)*.5);}'''
QUAD_FRAG='''#version 330
uniform sampler2D hud; in vec2 uv; out vec4 frag;
void main(){frag=texture(hud,uv);}'''

def is_software_gl(name):
    return any(x in str(name).lower() for x in ('llvmpipe','softpipe','swrast','swiftshader','software rasterizer','gdi generic','microsoft basic render'))

class GLRenderer:
    def __init__(self,w,h):
        import moderngl as gl
        self.gl=gl; pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3); pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3); pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE,24)
        pygame.display.set_mode((w,h),pygame.OPENGL|pygame.DOUBLEBUF|pygame.RESIZABLE)
        self.ctx=gl.create_context(require=330); self.particle_view=ParticleView(); self.max_size=min(32.,float(self.ctx.info.get("GL_POINT_SIZE_RANGE",(1.,32.))[1])); self.program=self.ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        self.palette_texture=self.ctx.texture((256,1),3,alignment=1); self.palette_texture.filter=(gl.NEAREST,gl.NEAREST); self.palette_name=None; self.program["depth_palette"].value=1
        self.quad_program=self.ctx.program(vertex_shader=QUAD_VERT,fragment_shader=QUAD_FRAG)
        self.quad_buffer=self.ctx.buffer(np.array([-1,-1,1,-1,-1,1,1,1],np.float32).tobytes()); self.quad=self.ctx.simple_vertex_array(self.quad_program,self.quad_buffer,'p'); self.quad_program['hud'].value=0
        self.vbo=None; self.vao=None; self.capacity=0; self.count=0; self.texture=None; self.size=None; self.resize(w,h)
    def resize(self,w,h):
        if self.size==(w,h):return
        self.size=(w,h); self.ctx.viewport=(0,0,w,h)
        if self.texture:self.texture.release()
        self.texture=self.ctx.texture((w,h),4); self.texture.filter=(self.gl.NEAREST,self.gl.NEAREST)
    def upload(self,points):
        self.count=len(points)
        if not self.count:return
        data=np.ascontiguousarray(points,dtype=np.float32).tobytes()
        if self.vbo is None or len(data)>self.capacity:
            if self.vao:self.vao.release();self.vbo.release()
            self.capacity=max(len(data),self.capacity*2)
            self.vbo=self.ctx.buffer(reserve=self.capacity,dynamic=True)
            self.vao=self.ctx.vertex_array(self.program,[(self.vbo,'3f 3f 1f','pos','rgb','distance0')])
        # Keep VAO/VBO handles; orphan storage to avoid waiting on previous draws.
        self.vbo.orphan(self.capacity)
        self.vbo.write(data)
    def draw(self,mvp,layer,size,hud):
        gl=self.gl; ctx=self.ctx; view=self.particle_view
        ctx.clear(*(c/255 for c in background_rgb(view)),1)
        ctx.enable_only(gl.DEPTH_TEST|gl.PROGRAM_POINT_SIZE|gl.BLEND)
        ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        if self.vao and self.count:
            if self.palette_name!=view.depth_colormap:
                self.palette_texture.write(palette_rgb(view.depth_colormap).tobytes(),alignment=1);self.palette_name=view.depth_colormap
            self.palette_texture.use(1)
            self.program['mvp'].write(np.ascontiguousarray(mvp.T,dtype=np.float32).tobytes())
            for key,val in dict(size=float(size),layer=int(layer),density=float(view.density),drift=float(view.drift),anim_time=float(view.time),splash=float(view.splash),max_size=self.max_size,square_points=int(view.style=="gather-square")).items(): self.program[key].value=val
            self.vao.render(mode=gl.POINTS,vertices=self.count)
        ctx.enable_only(gl.BLEND); ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        self.texture.write(pygame.image.tobytes(hud,'RGBA')); self.texture.use(0); self.quad.render(mode=gl.TRIANGLE_STRIP)
        pygame.display.flip()

class SoftwareRenderer:
    def __init__(self,w,h):
        pygame.display.set_mode((w,h),pygame.RESIZABLE); self.points=np.empty((0,7),np.float32); self.size=(w,h); self.cache=None; self.particle_view=ParticleView()
    def resize(self,w,h):self.size=(w,h)
    def upload(self,points):self.points=points;self.cache=None
    def draw(self,mvp,layer,size,hud):
        view=self.particle_view
        self.visible_points=0
        w,h=self.size; rw=min(w,960);rh=max(1,round(h*rw/w)); bg=background_rgb(view)
        img=np.empty((rh,rw,3),np.uint8); img[:]=bg
        if len(self.points):
            p=self.points; xyz,ids=display_points(p,view)
            clip=xyz@mvp[:,:3].T+mvp[:,3]; valid=clip[:,3]>.04
            clip=clip[valid]; ids=ids[valid]; ndc=clip[:,:3]/clip[:,3:4]; inside=(np.abs(ndc[:,:2])<=1).all(1)&(np.abs(ndc[:,2])<=1)
            self.visible_points=int(inside.sum()); ndc=ndc[inside]; dep=clip[inside,3]; ids=ids[inside]
            key=(layer,view.depth_colormap if layer==1 else None)
            if self.cache is None or self.cache[0]!=key:self.cache=(key,np.rint(layer_colors(p,layer,view.depth_colormap)*255).astype(np.uint8))
            colors=self.cache[1][ids]; x=np.clip(((ndc[:,0]+1)*.5*(rw-1)).astype(int),0,rw-1); y=np.clip(((1-ndc[:,1])*.5*(rh-1)).astype(int),0,rh-1)
            diameter=np.clip(size*np.clip(p[ids,6]/dep,.45,3.5),1,32)*rw/w
            img=splat_image(x,y,dep,colors,diameter,rw,rh,bg,style=view.style)
        surf=pygame.surfarray.make_surface(img.transpose(1,0,2)); screen=pygame.display.get_surface(); screen.blit(pygame.transform.scale(surf,(w,h)),(0,0));screen.blit(hud,(0,0));pygame.display.flip()
