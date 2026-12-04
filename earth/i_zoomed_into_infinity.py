#!/usr/bin/env python3
"""Offline vertical science Short. Dependencies: numpy, Pillow, FFmpeg."""
# Output : https://youtube.com/shorts/RTsTxpe4KQo?feature=share
'''
Source 
MODEL & LIMITATIONS
Recomputes the quadratic escape-time field per frame about -0.743643887037151+0.131825904205330i. The zoom is finite and uses double-precision arithmetic; no artificial enlargement is presented as new detail.
'''
import argparse
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W,H=540,960
TAU=2*math.pi
RESAMPLE=Image.Resampling.LANCZOS
DURATION=36
BEAT=6
WHITE='#f7f2df'
CYAN='#83f3e4'
GOLD='#ffc078'
PINK='#ff83b5'
MUTED='#7a9fae'
GRID='#263b4a'
DARK='#08131e'


def smooth(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)


def rgb(s):
    return tuple(bytes.fromhex(s.lstrip('#'))) if isinstance(s,str) else tuple(s)


def mix(a,b,u):
    return tuple(round(x+(y-x)*u) for x,y in zip(rgb(a),rgb(b)))


@lru_cache(maxsize=128)
def font(size,family='sans',bold=False):
    choices={'sans':'DejaVuSans','serif':'DejaVuSerif','mono':'DejaVuSansMono','italic':'DejaVuSerif'}
    name=choices[family]+('-Italic' if family=='italic' else '-Bold' if bold else '')+'.ttf'
    for candidate in (name,str(Path('/usr/share/fonts/truetype/dejavu')/name)):
        try: return ImageFont.truetype(candidate,max(8,int(size)))
        except OSError: pass
    try: return ImageFont.load_default(size=max(8,int(size)))
    except TypeError: return ImageFont.load_default()


def line(im,a,b,c,width=1):
    ImageDraw.Draw(im).line([tuple(a),tuple(b)],fill=rgb(c),width=width)


def path(im,points,c,width=1):
    if len(points)>1: ImageDraw.Draw(im).line([tuple(p) for p in points],fill=rgb(c),width=width,joint='curve')


def polygon(im,points,c):
    if len(points)>2: ImageDraw.Draw(im).polygon([tuple(p) for p in points],fill=rgb(c))


def dot(im,p,r,c,outline=None,width=1):
    x,y=p
    ImageDraw.Draw(im).ellipse((x-r,y-r,x+r,y+r),fill=rgb(c) if c is not None else None,outline=rgb(outline) if outline else None,width=width)


def rect(im,box,c,outline=None,width=1,radius=0):
    d=ImageDraw.Draw(im)
    if radius: d.rounded_rectangle(box,radius,fill=rgb(c) if c else None,outline=rgb(outline) if outline else None,width=width)
    else: d.rectangle(box,fill=rgb(c) if c else None,outline=rgb(outline) if outline else None,width=width)


def tag(im,p,text,c=WHITE,size=16,family='mono',anchor='lt',bold=False):
    ImageDraw.Draw(im).text(tuple(p),str(text),font=font(size,family,bold),fill=rgb(c),anchor=anchor)


def arrow(im,a,b,c=CYAN,width=2):
    line(im,a,b,c,width)
    delta=np.asarray(b)-a; n=np.linalg.norm(delta)
    if n>1:
        d=delta/n; q=np.array([-d[1],d[0]])
        polygon(im,[b,np.asarray(b)-d*11+q*5,np.asarray(b)-d*11-q*5],c)


def grid(im,x0=36,y0=287,x1=504,y1=714,step=47):
    for x in range(int(x0),int(x1)+1,step): line(im,(x,y0),(x,y1),GRID)
    for y in range(int(y0),int(y1)+1,step): line(im,(x0,y),(x1,y),GRID)


def glow_path(im,p,c,width=2):
    path(im,p,mix(DARK,c,.22),width+8)
    path(im,p,mix(DARK,c,.48),width+3)
    path(im,p,c,width)


def glow_dot(im,p,c,r=5):
    dot(im,p,r+7,mix(DARK,c,.19)); dot(im,p,r+3,mix(DARK,c,.5)); dot(im,p,r,c)


def heat(im,xy,c,strength=1.,radius=1):
    """Add particle density with a soft halo, vectorized at half resolution."""
    xy=np.asarray(xy)
    if not len(xy): return
    xx=np.rint(xy[:,0]/2).astype(int); yy=np.rint(xy[:,1]/2).astype(int)
    mask=(xx>=0)&(xx<W//2)&(yy>=0)&(yy<H//2)
    weights=np.broadcast_to(strength,(len(xy),))[mask]
    hist=np.bincount((yy[mask]*(W//2)+xx[mask]),weights=weights,minlength=W*H//4).reshape(H//2,W//2)
    density=np.uint8(np.clip(255*(1-np.exp(-hist)),0,255))
    layer=Image.fromarray(density).resize((W,H),Image.Resampling.BILINEAR)
    soft=layer.filter(ImageFilter.GaussianBlur(radius*3))
    alpha=(np.asarray(layer,dtype=np.float32)*.78+np.asarray(soft,dtype=np.float32)*.6)/255
    arr=np.asarray(im,dtype=np.float32); arr=arr+(255-arr)*np.clip(alpha[...,None],0,1)*(np.asarray(rgb(c))/255)
    im.paste(Image.fromarray(np.uint8(np.clip(arr,0,255))))


def background(seed,accent):
    y,x=np.mgrid[0:H,0:W].astype(np.float32); x/=W; y/=H
    rng=np.random.default_rng(seed)
    gl=np.exp(-((x-.48)/.65)**2-((y-.49)/.40)**2)
    vign=np.clip(1-.65*((x-.5)**2+(y-.48)**2),0,1)
    colors=np.array([8,14,24])+gl[...,None]*(np.asarray(rgb(accent))*.075+np.array([4,7,13]))
    colors*=vign[...,None]; colors+=rng.normal(0,.65,(H,W,1))
    im=Image.fromarray(np.uint8(np.clip(colors,0,255)))
    for _ in range(110):
        xx,yy=rng.integers(0,W),rng.integers(198,765)
        dot(im,(xx,yy),.6,mix('#14232f',accent,float(rng.uniform(.02,.14))))
    return im


def plaque(im,value,sub,c=CYAN,p=(43,712)):
    x,y=p
    tag(im,(x,y),value,c,26,'serif',bold=True)
    tag(im,(x,y+35),sub,MUTED,12)


def wrap(text,face,width):
    rows=['']; d=ImageDraw.Draw(Image.new('RGB',(1,1)))
    for word in text.split():
        cand=(rows[-1]+' '+word).strip()
        if rows[-1] and d.textlength(cand,font=face)>width: rows.append(word)
        else: rows[-1]=cand
    return rows


def fade_panel(w,h,color,top=True):
    u=np.linspace(0,1,h,dtype=np.float32)
    a=(1-u)**.85 if top else smooth(u/.72)
    data=np.zeros((h,w,4),dtype=np.uint8); data[:,:,:3]=rgb(color); data[:,:,3]=np.uint8(a[:,None]*244)
    return Image.fromarray(data,'RGBA')


def editorial_cards(width):
    s=width/W; accent=VIDEO['accent']; panel=VIDEO['panel']; ink=WHITE
    head=fade_panel(width,round(255*s),panel)
    d=ImageDraw.Draw(head); d.line((35*s,55*s,69*s,55*s),fill=rgb(accent),width=max(1,round(2*s)))
    d.text((80*s,47*s),VIDEO['eyebrow'],font=font(round(13*s),'mono'),fill=rgb(accent))
    rows=VIDEO['headline'].split('\n')
    for size in range(47 if len(rows)==3 else 53,27,-1):
        faces=[font(round(size*s),'italic' if i==len(rows)-1 else 'serif') for i in range(len(rows))]
        if all(d.textlength(r,font=f)<464*s for r,f in zip(rows,faces)): break
    for i,(r,f) in enumerate(zip(rows,faces)):
        d.text((35*s,(83+i*size*1.04)*s),r,anchor='lt',font=f,fill=rgb(accent if i==len(rows)-1 else ink))
    sections=[]; captions=[]
    for cue,beat in zip(VIDEO['cues'],VIDEO['beats']):
        sec=fade_panel(width,round(125*s),panel); ds=ImageDraw.Draw(sec)
        ds.line((35*s,50*s,66*s,50*s),fill=rgb(accent),width=max(1,round(2*s)))
        ds.text((77*s,43*s),VIDEO['eyebrow'],font=font(round(12*s),'mono'),fill=rgb(accent))
        for k in range(23,15,-1):
            f=font(round(k*s),'sans',True)
            if ds.textlength(cue,font=f)<470*s: break
        ds.text((35*s,72*s),cue,font=f,fill=rgb(ink)); sections.append(sec)
        cap=fade_panel(width,round(187*s),panel,False); dc=ImageDraw.Draw(cap)
        dc.line((35*s,38*s,35*s,114*s),fill=rgb(accent),width=max(1,round(2*s)))
        for k in range(25,17,-1):
            f=font(round(k*s),'sans',True); rows2=wrap(beat,f,432*s)
            if len(rows2)<=3: break
        for i,r in enumerate(rows2): dc.text((50*s,(78+(i-(len(rows2)-1)/2)*29)*s),r,font=f,fill=rgb(ink),anchor='lm')
        f=font(round(11*s),'mono')
        dc.text((35*s,130*s),VIDEO['model'],font=f,fill=rgb(accent))
        captions.append(cap)
    return head,sections,captions


def finish(state,t,width,height,cards):
    im=scene(state,t).resize((width,height),RESAMPLE).convert('RGBA'); s=width/W
    head,sections,captions=cards; cue=min(5,int(t//BEAT))
    if t<5.2: overlay=head
    elif t<6:
        overlay=head.copy(); overlay.putalpha(overlay.getchannel('A').point(lambda p: round(p*(1-float(smooth((t-5.2)/.8))))))
    else: overlay=sections[cue]
    im.alpha_composite(overlay,(0,0)); cap=captions[cue]; im.alpha_composite(cap,(0,height-cap.height))
    d=ImageDraw.Draw(im); y=round(920*s)
    d.line((35*s,y,502*s,y),fill=rgb('#4b525f'),width=max(1,round(s)))
    d.line((35*s,y,(35+467*t/DURATION)*s,y),fill=rgb(VIDEO['accent']),width=max(1,round(2*s)))
    return im.convert('RGB')


def timecode(t):
    ms=round(t*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); sec,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{sec:02},{ms:03}'


def write_sidecars(output):
    slug=VIDEO['slug']; beats=VIDEO['beats']
    (output/f'{slug}.srt').write_text(''.join(f'{i+1}\n{timecode(i*BEAT)} --> {timecode((i+1)*BEAT)}\n{b}\n\n' for i,b in enumerate(beats)),encoding='utf-8')
    chapters='\n'.join(f'{i*BEAT//60:02}:{i*BEAT%60:02}  {b}' for i,b in enumerate(beats))
    (output/f'{slug}_narration.txt').write_text(chapters+'\n',encoding='utf-8')
    sources='\n'.join(f'{a} — {b}' for a,b in VIDEO['sources'])
    (output/f'{slug}_youtube.txt').write_text(f"TITLE\n{VIDEO['title']}\n\nDESCRIPTION\n{VIDEO['description']}\n\nMODEL & LIMITATIONS\n{VIDEO['method']}\n\nSources\n{sources}\n\n{VIDEO['hashtags']}\n\nNARRATION AND TIMING\n{chapters}\n\nTAGS\n{', '.join(VIDEO['tags'])}\n",encoding='utf-8')


def score_only(duration,output):
    rate=24000; t=np.arange(round(rate*duration))/rate; rng=np.random.default_rng(VIDEO['seed']); base=VIDEO['sound']
    audio=np.zeros(t.size)
    for i,r in enumerate((1,1.5,2,2.997)):
        audio+=.055/(i+1)*np.sin(TAU*base*r*t+.9*np.sin(.31*t+i))
    pulse=np.exp(-5*((t*1.22)%1)); audio+=.047*pulse*np.sin(TAU*base*.5*t)
    audio+=.035*np.convolve(rng.normal(size=t.size),np.ones(13)/13,'same')
    for offset in range(0,math.ceil(duration),BEAT):
        delta=np.maximum(0,t-offset); audio+=.04*np.exp(-3*delta)*np.sin(TAU*320*np.log1p(3*delta)/3)*(t>=offset)
    audio*=smooth(t/.3)*smooth((duration-t)/.4)
    with wave.open(str(output),'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(np.int16(np.clip(audio,-1,1)*32767).tobytes())


def narration_path():
    folder=Path(__file__).resolve().parent
    for base in (folder.parent/'audio',folder/'audio',folder):
        for ext in ('.m4a','.wav','.mp3'):
            p=base/(VIDEO['slug']+ext)
            if p.is_file(): return p
    return None


def main():
    parser=argparse.ArgumentParser(description=VIDEO['title'])
    parser.add_argument('--output',type=Path,default=Path('.'))
    parser.add_argument('--width',type=int,default=1080,help='Vertical 9:16 width; defaults to 1080.')
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--preview-seconds',type=float,help='Render opening only; full sidecars still written.')
    parser.add_argument('--stills',action='store_true',help='Export PNG stills at 1, 15 and 28 seconds (or equivalent).')
    parser.add_argument('--stills-only',action='store_true',help='Export stills and sidecars without MP4.')
    parser.add_argument('--no-voice',action='store_true',help='Use original synthesized ambient score only.')
    parser.add_argument('--audio',type=Path,help='Use a supplied, timed narration or full audio mix.')
    parser.add_argument('--metadata-only',action='store_true',help='Write SRT, narration and YouTube TXT only.')
    args=parser.parse_args()
    if args.width<180 or args.width%2 or not 1<=args.fps<=120: parser.error('width must be even and >=180; fps must be 1–120')
    if args.preview_seconds is not None and (not math.isfinite(args.preview_seconds) or args.preview_seconds<=0): parser.error('preview seconds must be finite and positive')
    if args.audio and args.no_voice: parser.error('choose --audio or --no-voice, not both')
    if args.audio and not args.audio.is_file(): parser.error('audio file not found')
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True); write_sidecars(output)
    if args.metadata_only: print(f'Wrote sidecars to {output}'); return
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg and not args.stills_only: parser.error('Install FFmpeg and add it to PATH.')
    width=args.width; height=2*round(width*8/9)
    duration=min(args.preview_seconds or DURATION,DURATION); count=math.ceil(duration*args.fps)
    audio=None if args.no_voice else (args.audio or narration_path())
    state=setup(); cards=editorial_cards(width)
    if args.stills or args.stills_only:
        folder=output/(VIDEO['slug']+'_stills'); folder.mkdir(exist_ok=True)
        for stamp in (1,round(DURATION*15/36),round(DURATION*28/36)):
            finish(state,stamp,width,height,cards).save(folder/f'{stamp:02d}s.png')
        print(f'Wrote stills to {folder}')
    if args.stills_only: return
    slug=VIDEO['slug']+('_preview' if duration<DURATION else ''); final=output/(slug+'.mp4')
    with tempfile.TemporaryDirectory(dir=output,prefix='.render-') as tmp:
        tmp=Path(tmp); audio_path=audio or tmp/'score.wav'; rendered=tmp/'finished.mp4'
        if audio is None: score_only(count/args.fps,audio_path)
        cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}', '-framerate',str(args.fps),'-i','-', '-i',str(audio_path),'-map','0:v:0', '-map','1:a:0','-af','apad', '-c:v','libx264','-preset','fast','-threads','2','-crf','17','-pix_fmt','yuv420p','-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-c:a','aac','-b:a','160k','-t',f'{count/args.fps:.9f}','-movflags','+faststart',str(rendered)]
        worker=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(count):
                worker.stdin.write(finish(state,i/args.fps,width,height,cards).tobytes())
                if i%(args.fps*BEAT)==0: print(f"{VIDEO['title']} | {i+1}/{count} frames",flush=True)
        finally:
            try: worker.stdin.close()
            finally: status=worker.wait()
        if status: raise RuntimeError(f'FFmpeg failed: {status}')
        rendered.replace(final)
    print(f'Created {final}\nAudio: '+('supplied audio' if audio else 'original synthesized score (no narration file supplied)'))

# Actual escape-time quadratic iteration. Continuous logarithmic camera.
def fractal_params(t):
    p=float(smooth(t/DURATION)); mode=VIDEO['scene']
    if mode=='universe':
        return complex(-.55+.00*p,.01),3.25/(1+1.2*p),int(14+150*p)
    if mode=='mandelbrot':
        return complex(-.745,.115),3.2*math.exp(-math.log(2.9e3)*p),int(110+300*p)
    if mode=='infinity':
        c=complex(-.743643887037151,.131825904205330)
        return c,2.85*math.exp(-math.log(1.5e6)*p),int(120+580*p)
    # A real period-3 miniature Mandelbrot near the negative real axis.
    # This window surrounds the period-three component at about -1.75.
    span=3.2*math.exp(-math.log(3.2/.060)*p)
    target=-1.765
    center=target+(-.55-target)*((span/3.2)**1.8)
    return complex(center,0),span,int(110+280*p)


def escape_image(center,span,max_iter,w=420,h=470):
    x=np.linspace(center.real-span/2,center.real+span/2,w)
    y=np.linspace(center.imag+span*h/w/2,center.imag-span*h/w/2,h)
    c=(x[None,:]+1j*y[:,None]).ravel(); z=np.zeros_like(c); values=np.full(c.size,-1.,dtype=np.float64)
    q=(c.real-.25)**2+c.imag**2
    interior=(q*(q+c.real-.25)<=.25*c.imag**2)|((c.real+1)**2+c.imag**2<=.0625)
    indices=np.flatnonzero(~interior); z=z[indices]; ca=c[indices]
    for i in range(max_iter):
        if len(indices)==0: break
        z=z*z+ca; sq=z.real*z.real+z.imag*z.imag; leave=sq>4
        if leave.any():
            values[indices[leave]]=i+1-np.log2(np.log(np.sqrt(sq[leave])))
            keep=~leave; z=z[keep]; ca=ca[keep]; indices=indices[keep]
    palette=np.array([rgb(x) for x in VIDEO['palette']],dtype=np.float32)
    v=np.maximum(0,values); phase=(np.log1p(v)*.27+v*.010)%1
    scale=phase*(len(palette)-1); lo=np.minimum(scale.astype(int),len(palette)-2); frac=scale-lo
    col=palette[lo]*(1-frac[:,None])+palette[lo+1]*frac[:,None]
    col[values<0]=rgb('#07111d')
    return Image.fromarray(np.uint8(col.reshape(h,w,3)))


def setup():
    bg=background(VIDEO['seed'],VIDEO['accent']); return {'bg':bg,'cache':{}}


def mini_map(im,center,span,state):
    cache=state['cache']
    if 'map' not in cache: cache['map']=escape_image(complex(-.55,0),3.3,100,130,95)
    im.paste(cache['map'],(378,617)); rect(im,(377,616,508,712),None,'#607d85')
    xx=378+(center.real-(-.55-3.3/2))/3.3*130
    yy=617+(3.3*95/130/2-center.imag)/(3.3*95/130)*95
    rad=max(3,min(35,span/3.3*65)); rect(im,(xx-rad,yy-rad,xx+rad,yy+rad),None,WHITE,1)
    tag(im,(378,716),'OVERVIEW',MUTED,10)


def mandel_scene(state,t):
    im=state['bg'].copy(); center,span,n=fractal_params(t)
    # Field calculated at the exact view for each frame; no fabricated detail.
    # Keep modest working dimensions; delivery resized by renderer.
    field=escape_image(center,span,n,400,405).resize((494,500),Image.Resampling.BICUBIC)
    im.paste(field,(23,214)); rect(im,(22,213,517,714),None,'#365466')
    if VIDEO['scene']=='universe':
        tag(im,(35,232),'zₙ₊₁ = zₙ² + c',WHITE,24,'serif')
        tag(im,(36,266),'z₀ = 0',CYAN,13)
        plaque(im,f'{n} iterations','ESCAPE-TIME LIMIT',VIDEO['accent'],(35,724))
    else:
        plaque(im,f'{3.2/span:,.0f}×' if 3.2/span>=1 else '1×','MAGNIFICATION (RELATIVE)',VIDEO['accent'],(35,724))
        mini_map(im,center,span,state)
    return im


def sierpinski(state,t):
    im=state['bg'].copy(); base=np.array([[270.,216.],[31.,672.],[509.,672.]])
    level=min(8,max(0,int((t-3)/3.5)))
    tris=base[None,:,:]
    for i in range(level):
        mids=(tris+np.roll(tris,-1,axis=1))/2
        a,b,c=tris.transpose(1,0,2); ab,bc,ca=mids.transpose(1,0,2)
        tris=np.concatenate((np.stack((a,ab,ca),axis=1),np.stack((ab,b,bc),axis=1),np.stack((ca,bc,c),axis=1)))
    for tri in tris: polygon(im,tri,mix('#123948',VIDEO['accent'],.72))
    # Outline the three first-generation regions and highlight a selected copy.
    for tri in ((base,) if level==0 else (base, (base+base[0])/2,(base+base[1])/2,(base+base[2])/2)): path(im,np.vstack((tri,tri[0])),mix(DARK,VIDEO['accent'],.5),2)
    if t>18:
        tri=(base+base[0])/2; path(im,np.vstack((tri,tri[0])),GOLD,3)
        tag(im,(270,437),'SAME RULE',GOLD,15,anchor='mt')
    plaque(im,f'Level {level}  •  {3**level:,} triangles','RECURSIVE SUBDIVISION',VIDEO['accent'],(35,720))
    return im



def scene(state,t):
    return sierpinski(state,t) if VIDEO['scene']=='sierpinski' else mandel_scene(state,t)


VIDEO = {'slug': '51_i_zoomed_into_infinity',
 'title': 'I Zoomed Into Infinity',
 'headline': 'I Zoomed Into\nInfinity',
 'scene': 'infinity',
 'eyebrow': 'DEEP FRACTAL ZOOM',
 'accent': '#ff9ccc',
 'panel': '#0a1724',
 'model': 'MANDELBROT / 64-BIT NUMERICS',
 'seed': 5168,
 'sound': 72,
 'description': 'A continuous zoom heads toward a famous seahorse-valley boundary coordinate, reaching '
                'more than a million times the starting magnification.',
 'method': 'Recomputes the quadratic escape-time field per frame about '
           '-0.743643887037151+0.131825904205330i. The zoom is finite and uses double-precision '
           'arithmetic; no artificial enlargement is presented as new detail.',
 'sources': [('Boston University — The Mandelbrot Set',
              'https://math.bu.edu/DYSYS/FRACGEOM/node2.html')],
 'cues': ['A familiar outline',
          'Choose one point',
          'Zoom exponentially',
          'Thousands of times closer',
          'Over a million times',
          'Infinity is mathematical'],
 'beats': ['We begin with the familiar outline of the Mandelbrot set.',
           'Now choose a tiny spot along its endlessly intricate boundary.',
           'Every few seconds, the visible window shrinks by an increasing factor.',
           'At thousands of times magnification, new filaments and swirls appear.',
           'The computed view eventually reaches more than a million times its starting scale.',
           'This zoom is finite. The mathematical object itself has no final resolution.'],
 'tags': ['shorts',
          'science',
          'python',
          'math visualization',
          'fractal geometry',
          'simulation',
          'educational'],
 'hashtags': '#Shorts #Mathematics #Fractalgeometry',
 'palette': ['#100c23', '#322768', '#7354b2', '#ff7fa8', '#ffdaa1', '#6730a3', '#101b36', '#100c23']}
DURATION=36
BEAT=6



if __name__ == "__main__":
    main()
