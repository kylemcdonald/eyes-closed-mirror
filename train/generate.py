"""Make synthetic (eyes open, eyes closed) portrait pairs with Qwen-Image-2.1-Turbo.

Each person is invented from a random description. No visitor photo is used: only the general look of the archive
(warm, soft, often dim, lit from one side; webcam and phone framing) was measured and written into the prompts.
Resumable: a pair that already exists is skipped.  python generate.py --start 0 --count 2000
Pale lashes, very dark skin, lids with and without a crease:  python generate.py --start 3000 --count 1200 --closed-first
"""
import argparse, json, os, random, shutil, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('USE_HUB_KERNELS', 'NO')  # plain PyTorch, no compiled kernels from the Hub
from pathlib import Path
import torch
from PIL import Image
from diffusers import QwenImage21Pipeline
from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

OUT = Path(__file__).resolve().parent.parent / 'data/eyelid-net/pairs'
MODEL = 'Qwen/Qwen-Image-2.1-Turbo'
CLOSE = ('Edit this photo so the person has both eyes gently and fully closed, as if peacefully resting: smooth upper eyelids '
         'lowered over the eyes, lashes resting against the lower lid. Change only the eyelids. Keep everything else exactly '
         'identical: same face, identity, skin, expression, eyebrows, glasses, head pose, framing, lighting, colors, noise, '
         'blur and background. Photorealistic.')

# The same person with the eyes on their way down, made from the open photo. The answer is the closed photo as before, so a
# picture taken in the middle of a blink still ends with both eyes fully closed.
KEEP = ' Change only the eyelids and the eyes. Keep everything else exactly identical: same face, identity, skin, expression, eyebrows, glasses, head pose, framing, lighting, colors, noise, blur and background. Photorealistic.'
HALF = {
    'half': 'Edit this photo so both eyes are half closed, caught in the middle of a blink: the upper eyelids cover the upper half of each iris, the lower half of the iris is still visible.',
    'nearly': 'Edit this photo so both eyes are almost closed, at the end of a blink: only a very thin slit of the eye is still visible between the upper and lower eyelid.',
    'squint': 'Edit this photo so the person squints hard: both eyes narrowed to slits, upper and lower eyelids pressed towards each other, slightly wrinkled skin around the eyes.',
    'down': 'Edit this photo so the person looks down at something below the camera: the upper eyelids are lowered and only a small part of each iris is visible under them.',
    'left': "Edit this photo so the eye on the left side of the picture is fully closed and the eye on the right side of the picture stays wide open, as in a wink with a relaxed face.",
    'right': "Edit this photo so the eye on the right side of the picture is fully closed and the eye on the left side of the picture stays wide open, as in a wink with a relaxed face.",
    'sleepy': 'Edit this photo so the person looks very sleepy: heavy upper eyelids droop over both eyes and cover most of each iris.',
}
HALVES = ['half', 'half', 'nearly', 'squint', 'down', 'left', 'right', 'sleepy']

ORIGIN = ['West African', 'East African', 'Black American', 'Afro-Caribbean', 'North African', 'Middle Eastern', 'Persian', 'Turkish',
          'North Indian', 'South Indian', 'Bangladeshi', 'Chinese', 'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Filipino', 'Indonesian',
          'Mongolian', 'Central Asian', 'Polynesian', 'Aboriginal Australian', 'Native American', 'Mexican', 'Brazilian', 'Colombian',
          'Andean', 'Northern European', 'Eastern European', 'Mediterranean', 'Irish', 'Ashkenazi Jewish', 'mixed-race']
AGE = ['in their early 20s'] * 3 + ['in their late 20s'] * 3 + ['in their 30s'] * 4 + ['in their 40s'] * 3 + ['in their 50s'] * 3 + ['in their 60s'] * 2 + ['in their 70s', 'in their 80s']
GLASSES = [''] * 13 + ['wearing thin metal-framed glasses', 'wearing thick black-framed glasses', 'wearing round tortoiseshell glasses',
           'wearing rimless glasses', 'wearing clear plastic-framed glasses', 'wearing glasses with a faint screen reflection in the lenses']
HAIR = ['short hair', 'a shaved head', 'long straight hair', 'long wavy hair', 'curly hair', 'coily natural hair', 'braids', 'a messy bun',
        'bangs falling near the eyebrows', 'thinning hair', 'grey hair', 'dyed hair', 'a headscarf', 'a baseball cap', 'a beanie', 'hair partly over the forehead']
EYES = ['', '', '', 'with monolid eyes', 'with hooded eyelids', 'with deep-set eyes', 'with large round eyes', 'with light blue eyes', 'with green eyes',
        'with pale grey eyes', 'with very dark eyes', 'with tired eyes and under-eye bags', 'with slightly squinting eyes', 'with crow\'s feet']
MAKEUP = [''] * 6 + ['with dark eyeliner and mascara', 'with colorful eyeshadow', 'with long false lashes', 'with smudged eyeliner', 'with thin pale eyebrows', 'with thick dark eyebrows']
SKIN = [''] * 5 + ['with freckles', 'with visible pores and blemishes', 'with a beard', 'with stubble', 'with a mustache', 'with an eyebrow piercing', 'with oily, shiny skin', 'with moles']
MOOD = ['a neutral expression'] * 4 + ['a slight smile', 'a big smile', 'a curious look', 'a bored look', 'slightly parted lips', 'raised eyebrows', 'a serious look', 'an amused smirk']
GAZE = ['looking into the camera'] * 5 + ['looking just below the camera at the screen'] * 4 + ['glancing slightly to one side']
POSE = ['facing the camera straight on'] * 6 + ['head tilted slightly to one side', 'head turned very slightly left', 'head turned very slightly right', 'chin slightly raised', 'chin slightly lowered']
CAMERA = ['laptop webcam photo, camera slightly below eye level, soft and slightly noisy'] * 4 + \
         ['phone selfie held at arm\'s length, front camera, slight wide-angle distortion'] * 4 + \
         ['low-quality 720p webcam frame, compressed, soft focus', 'external webcam photo from above eye level', 'dim phone selfie with visible sensor noise',
          'sharp modern phone selfie', 'tablet front camera photo, slightly hazy lens']
LIGHT = ['warm dim indoor lamp light from one side', 'warm ceiling light at night', 'the bluish glow of a screen in a dark room', 'soft window light from the left',
         'soft window light from the right', 'mixed warm lamp and cool screen light', 'flat office lighting', 'strong backlight from a window with the face in shadow',
         'red-tinted gallery lighting', 'overcast daylight outdoors', 'direct sunlight with hard shadows', 'dim bar lighting', 'bright even light', 'overhead light casting shadows in the eye sockets']
PLACE = ['a living room', 'a bedroom', 'a home office', 'a kitchen', 'a cafe', 'an open-plan office', 'a dark gallery', 'a train', 'a hallway', 'a studio with cluttered shelves', 'a street', 'a plain wall', 'a car interior', 'a park']


WIDE_FROM = 1200  # people from here on have the eyes the first network got wrong: wide open and staring, on detailed skin
WIDE = ['with wide-open staring eyes, white visible above the iris', 'with very large wide-open eyes', 'with raised eyelids and a startled stare', 'with bright wide eyes and clear white sclera']
DETAIL = ['with dense freckles across the eyelids and cheeks', 'with fair, slightly pink skin', 'with visible pores and fine lines on the eyelids', 'with many small moles', 'with bare skin, no makeup', 'with uneven skin tone']

DEEP_FROM = 1500  # and from here on the ones the second network left half open: deep-set eyes close under the brows, phone light, turned heads
DEEP = ['with deep-set eyes close under low, straight, heavy eyebrows', 'with deep-set eyes in the shadow of a strong brow ridge', 'with hooded eyes and thick low eyebrows',
        'with narrow, slightly squinting deep-set eyes', 'with small eyes close under dark bushy eyebrows', 'with a furrowed brow pressing down on the eyes', 'with heavy-lidded, tired, half-lowered eyes']
PHONE = ['phone selfie held at arm\'s length, front camera'] * 3 + ['phone selfie held low, seen slightly from below', 'dim phone selfie with visible sensor noise', 'phone selfie held close, wide-angle distortion', 'laptop webcam photo, soft and slightly noisy']
SIDE = ['bright window light from one side, the other half of the face dark', 'direct sun on one side of the face, almost burnt out', 'a single warm lamp from one side in a dark room',
        'the glow of a phone screen from below in a dark room', 'overhead light casting shadows in the eye sockets', 'even indoor light', 'soft window light', 'red neon light', 'flat office lighting']
TURN = ['facing the camera'] * 3 + ['head turned about 20 degrees to the left', 'head turned about 20 degrees to the right', 'head turned about 30 degrees to the left', 'head turned about 30 degrees to the right',
        'head tilted to one side', 'chin lowered, looking up at the camera', 'chin raised, looking down at the camera']


CLOSE_FROM = 1800  # and from here on: the face large in the picture, for fine detail, and strong colored light
COLORED = ['deep red light from one side, the other side of the face dark', 'saturated red light filling a dark room', 'magenta and red party light', 'deep blue light from one side', 'purple neon light',
           'green and red colored light from two sides', 'strong orange light from one side in a dark room'] + LIGHT + SIDE


# The other way round (--closed-first): first the person with closed eyes, then the same person with open ones. Asked to close
# the eyes of somebody with pale lashes, Qwen makes the lashes dark, whatever the instruction says. Asked for a picture of closed
# eyes with pale lashes, it draws them, and the opened eyes mostly keep their color. The lids have more natural creases too.
FAIR = ['light blond hair, pale blond eyebrows and pale blond eyelashes', 'strawberry blond hair and almost invisible pale eyelashes', 'ginger red hair, light orange eyebrows and light orange eyelashes',
        'copper red hair and light reddish-brown eyelashes', 'platinum blond hair and very light eyelashes', 'dark blond hair and light brown eyelashes', 'grey hair, grey eyebrows and grey eyelashes', 'white hair and light grey eyelashes']
FAIR_ORIGIN = ['Irish', 'Scottish', 'Scandinavian', 'Dutch', 'Northern European', 'Eastern European', 'Polish', 'German', 'Ashkenazi Jewish', 'mixed-race']
DARK_ORIGIN = ['South Sudanese', 'Senegalese', 'Nigerian', 'Ghanaian', 'Congolese', 'Kenyan', 'Haitian', 'Black American', 'Tamil', 'Papua New Guinean', 'Aboriginal Australian', 'Melanesian']
SHADE = ['with very dark, deep brown-black skin'] * 3 + ['with dark brown skin']
LASHES = ['short, sparse eyelashes', 'natural eyelashes', 'natural eyelashes', 'long, thick natural eyelashes', 'very long, curled natural eyelashes']
PAINTED = ['very long eyelashes with black mascara', 'long false eyelashes', 'thick black mascara and dark eyeliner', 'colorful eyeshadow and long eyelashes']
LID = ['a clear, deep crease running across each closed upper eyelid', 'a soft, thin crease line across the middle of each closed upper eyelid', 'two or three fine creases across each closed upper eyelid', '', '', '']
SMOOTH = ['smooth closed monolid eyelids without any crease', 'full, smooth closed eyelids without a crease']
EAST = ('Chinese', 'Japanese', 'Korean', 'Mongolian', 'Vietnamese')
REST = ['Both eyes gently and fully closed, as if resting, the lashes lying against the skin below the eye'] * 3 + ['Both eyes calmly closed, face relaxed', 'Both eyes fully closed, a very slight smile']
# Drawn closed first, very dark skin gets lines across the lids twice as deep as anybody else's, and the network gave them to everybody
# with dark skin. Closing the open photo gives calm lids. The new pair keeps the person's group in train.py's held-out split.
AGAIN = 1800
OPEN = 'Edit this photo so the person has both eyes open and looks into the camera, relaxed, with natural eyes. The eyelashes keep exactly the color and length they have in the photo.'


PALE_FROM = 4200  # up to PALE_FROM + 599: nobody but people with really light lashes. Named among other things, Qwen mostly ignored them
PALEST = ['snow-white eyelashes, snow-white eyebrows and white hair', 'pure white eyelashes and pale blond eyebrows', 'white-blond eyelashes, almost the color of the skin, white-blond eyebrows and hair',
          'pale golden-blond eyelashes, much lighter than the shadow under them, blond eyebrows and hair', 'light copper-orange eyelashes, light orange eyebrows and ginger hair', 'silver-white eyelashes, silver eyebrows and silver hair',
          'colorless, translucent blond eyelashes that are hard to see, very light eyebrows and light blond hair']


def palest(i):
    r = random.Random(f'palest-{i}'); who = r.choice(['man', 'woman']); lid = r.choice(LID)
    origin = r.choice(FAIR_ORIGIN * 4 + ['West African', 'Black American', 'Indian', 'Japanese', 'Brazilian']); albino = 'a person with albinism, ' if origin not in FAIR_ORIGIN or r.random() < 0.25 else ''
    return 'fair', (f'Macro-sharp candid photo of a face with closed eyes. The most important detail: {r.choice(PALEST)}. No mascara, no makeup, no dark lashes at all: every single eyelash is light. {albino}{origin} adult {who} {r.choice(AGE)}'
        f'{", with freckles" if r.random() < 0.3 else ""}. {r.choice(REST)}{", " + lid if lid else ""}, {r.choice(POSE + ["facing the camera straight on"] * 8)}. Close-up, the face fills most of the square frame. '
        f'{r.choice(LIGHT + ["soft window light", "bright even light", "overcast daylight"] * 4).capitalize()}, in {r.choice(PLACE)}. Front camera phone photo, ordinary real person, natural skin texture, no retouching.')


def sleeper(i):
    """Somebody with closed eyes: a third with light lashes, a third with very dark skin, a third like everybody else."""
    if i >= PALE_FROM: return palest(i)
    r = random.Random(f'sleeper-{i}'); kind = ('fair', 'dark', 'any')[i % 3]; who = r.choice(['man', 'woman'])
    origin = r.choice({'fair': FAIR_ORIGIN, 'dark': DARK_ORIGIN, 'any': ORIGIN}[kind])
    painted = who == 'woman' and r.random() < (0.12 if kind == 'fair' else 0.4)
    lid = r.choice(SMOOTH) if origin in EAST and r.random() < 0.6 else r.choice(LID)
    hair = r.choice(FAIR) if kind == 'fair' else r.choice([h for h in HAIR if h not in ('grey hair', 'dyed hair')])
    lashes = r.choice(PAINTED) if painted else 'no makeup, no mascara' if kind == 'fair' else r.choice(LASHES) + ', no makeup'
    bits = [b for b in (r.choice(SHADE) if kind == 'dark' else '', r.choice(['', '', 'with freckles', 'with visible pores', 'with stubble' if who == 'man' else '', 'with deep-set eyes', 'with hooded eyelids']) if not lid else '') if b]
    return kind, (f'Candid unedited {r.choice(CAMERA + ["sharp modern phone selfie held close", "crisp front camera phone portrait"] * 6)}. {r.choice(["Tight close-up of the face, cropped at the hairline and the chin,", "Close-up of the face"])} of one {origin} adult {who} '
        f'{r.choice(AGE)}{" " + ", ".join(bits) if bits else ""}, with {hair}, {lashes}. {r.choice(REST)}{", " + lid if lid else ""}, {r.choice(POSE + ["facing the camera straight on"] * 8)}. The face is centered and fills most of the square frame. '
        f'{r.choice(LIGHT + ["soft window light", "bright even light", "overcast daylight"] * 3).capitalize()}, in {r.choice(PLACE)}. Ordinary real person, natural skin texture, not a model, no retouching.')


def person(i):
    r = random.Random(f'eyelid-{i}')
    EYES, SKIN, MAKEUP, CAMERA, LIGHT, POSE = (globals()[k] for k in ('EYES', 'SKIN', 'MAKEUP', 'CAMERA', 'LIGHT', 'POSE'))
    if i >= CLOSE_FROM: LIGHT, POSE, CAMERA = COLORED, POSE + TURN, ['sharp modern phone selfie held close', 'crisp front camera phone portrait', 'high-resolution webcam photo'] * 3 + PHONE
    elif i >= DEEP_FROM: EYES, MAKEUP, CAMERA, LIGHT, POSE = DEEP, [''], PHONE, SIDE, TURN
    elif i >= WIDE_FROM: EYES, SKIN, MAKEUP = WIDE, DETAIL, ['']
    who = r.choice(['man', 'woman'] * 9 + ['androgynous person', 'person'])
    bits = [b for b in (r.choice(EYES), r.choice(MAKEUP) if who != 'man' or r.random() < 0.15 else '', r.choice(SKIN), r.choice(GLASSES)) if b]
    if who == 'woman':
        bits = [b for b in bits if b not in ('with a beard', 'with stubble', 'with a mustache')]
    return (f'Candid unedited {r.choice(CAMERA)}. {"Tight close-up of the face, cropped at the hairline and the chin," if i >= CLOSE_FROM else "Head-and-shoulders close-up"} of one {r.choice(ORIGIN)} adult {who} {r.choice(AGE)} with {r.choice(HAIR)}'
            f'{", " + ", ".join(bits) if bits else ""}. {r.choice(MOOD).capitalize()}, eyes open, {r.choice(GAZE)}, {r.choice(POSE)}. The face is centered '
            f'and fills {"nearly all" if i >= CLOSE_FROM else "about half"} of the square frame. {r.choice(LIGHT).capitalize()}, in {r.choice(PLACE)}. Ordinary real person, natural skin '
            f'texture, not a model, no retouching.')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--start', type=int, default=0); a.add_argument('--count', type=int, default=8)
    a.add_argument('--batch', type=int, default=1); a.add_argument('--size', type=int, default=1024)
    a.add_argument('--vram', type=float, default=0.8, help='largest share of the GPU memory to take')
    a.add_argument('--small', action='store_true', help='the image model in 4 bits too: slower to load, about half the memory')
    a.add_argument('--out', type=Path, default=OUT)
    a.add_argument('--closed-first', action='store_true', help='draw the closed eyes first and then open them (sleeper)')
    a.add_argument('--again', action='store_true', help='close the opened eyes of the people with very dark skin once more, as a pair of its own (AGAIN)')
    a.add_argument('--half', action='store_true', help='add a third picture to pairs that exist: the eyes on their way down (HALF)')
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.vram)
    # Both networks at full size just miss 32 GB. In 4 bits the text encoder fits next to the image model, which is much
    # faster than moving them on and off the GPU.
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, subfolder='text_encoder', dtype=torch.bfloat16, device_map={'': 0}, 
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16))
    parts = {}
    if a.small:
        from diffusers import AutoModel, BitsAndBytesConfig as Bits
        parts['transformer'] = AutoModel.from_pretrained(MODEL, subfolder='transformer', torch_dtype=torch.bfloat16, device_map={'': 0},
            quantization_config=Bits(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16))
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, text_encoder=text_encoder, torch_dtype=torch.bfloat16, **parts)
    if not a.small: pipe.transformer.to('cuda')
    pipe.vae.to('cuda')
    pipe.vae.enable_slicing()  # decode one image at a time, in large overlapping tiles
    pipe.vae.enable_tiling(640, 640, 384, 384)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    pipe.set_progress_bar_config(disable=True)
    if a.half:
        todo = [i for i in range(a.start, a.start + a.count) if (a.out / f'{i:05d}.json').exists() and not (a.out / f'{i:05d}-half.json').exists()]
        t0 = time.time()
        for k, i in enumerate(todo):
            kind = random.Random(f'half-{i}').choice(HALVES)
            torch.cuda.empty_cache()
            try:
                im = pipe(prompt=HALF[kind] + KEEP, image=Image.open(a.out / f'{i:05d}-open.jpg').convert('RGB'), width=a.size, height=a.size, generator=torch.Generator('cpu').manual_seed(i * 2 + 7)).images[0]
            except torch.OutOfMemoryError:
                print('out of GPU memory, skipped', i, flush=True); torch.cuda.empty_cache(); time.sleep(10); continue
            im.convert('RGB').save(a.out / f'{i:05d}-half.jpg', quality=95)
            (a.out / f'{i:05d}-half.json').write_text(json.dumps({'id': i, 'kind': kind, 'model': 'Qwen-Image-2.1-Turbo'}))
            if k % 10 == 9: print(f'{k + 1}/{len(todo)} half closed  left {(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f} min', flush=True)
        return
    if a.again:
        todo = [i for i in range(a.start, a.start + a.count) if (a.out / f'{i:05d}.json').exists() and not (a.out / f'{i + AGAIN:05d}.json').exists()]
        todo = [(i, d) for i in todo for d in [json.loads((a.out / f'{i:05d}.json').read_text())] if d.get('first') == 'closed' and d['kind'] == 'dark']; t0 = time.time()
        for k, (i, d) in enumerate(todo):
            torch.cuda.empty_cache(); opened = a.out / f'{i:05d}-open.jpg'; n = i + AGAIN
            try: im = pipe(prompt=CLOSE, image=Image.open(opened).convert('RGB'), width=a.size, height=a.size, generator=torch.Generator('cpu').manual_seed(n * 2 + 1)).images[0]
            except torch.OutOfMemoryError: print('out of GPU memory, skipped', i, flush=True); torch.cuda.empty_cache(); time.sleep(10); continue
            im.convert('RGB').save(a.out / f'{n:05d}-closed.jpg', quality=95); shutil.copy(opened, a.out / f'{n:05d}-open.jpg')
            (a.out / f'{n:05d}.json').write_text(json.dumps({'id': n, 'prompt': d['prompt'], 'again': i, 'kind': 'dark', 'model': 'Qwen-Image-2.1-Turbo'}))
            if k % 10 == 9: print(f'{k + 1}/{len(todo)} closed again  left {(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f} min', flush=True)
        return
    todo = [i for i in range(a.start, a.start + a.count) if not (a.out / f'{i:05d}.json').exists()]
    if a.closed_first:
        t0 = time.time()
        for k, i in enumerate(todo):
            kind, prompt = sleeper(i); draw = lambda salt, **more: pipe(width=a.size, height=a.size, generator=torch.Generator('cpu').manual_seed(i * 2 + salt), **more).images[0].convert('RGB')
            try:
                torch.cuda.empty_cache(); closed = draw(0, prompt=prompt); torch.cuda.empty_cache(); opened = draw(1, prompt=OPEN + KEEP, image=closed)
            except torch.OutOfMemoryError:
                print('out of GPU memory, trying again', i, flush=True); torch.cuda.empty_cache(); time.sleep(20); todo.append(i); continue
            opened.save(a.out / f'{i:05d}-open.jpg', quality=95); closed.save(a.out / f'{i:05d}-closed.jpg', quality=95)
            (a.out / f'{i:05d}.json').write_text(json.dumps({'id': i, 'prompt': prompt, 'first': 'closed', 'kind': kind, 'model': 'Qwen-Image-2.1-Turbo'}))
            if k % 10 == 9: print(f'{k + 1}/{len(todo)} closed first  left {(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f} min', flush=True)
        return
    t0 = time.time()
    for k in range(0, len(todo), a.batch):
        ids = todo[k:k + a.batch]
        gens = lambda salt: [torch.Generator('cpu').manual_seed(i * 2 + salt) for i in ids]
        prompts = [person(i) for i in ids]
        t = time.time()
        try:
            opened = pipe(prompt=prompts, width=a.size, height=a.size, generator=gens(0)).images
            t1 = time.time(); torch.cuda.empty_cache()
            closed = [pipe(prompt=CLOSE, image=im.convert('RGB'), width=a.size, height=a.size, generator=g).images[0]
                      for im, g in zip(opened, gens(1))]
        except torch.OutOfMemoryError:  # something else needed the GPU for a moment: leave these for the next run
            print('out of GPU memory, skipped', ids, flush=True)
            torch.cuda.empty_cache(); time.sleep(10); continue
        t2 = time.time()
        for i, p, o, c in zip(ids, prompts, opened, closed):
            o.convert('RGB').save(a.out / f'{i:05d}-open.jpg', quality=95)
            c.convert('RGB').save(a.out / f'{i:05d}-closed.jpg', quality=95)
            (a.out / f'{i:05d}.json').write_text(json.dumps({'id': i, 'prompt': p, 'model': 'Qwen-Image-2.1-Turbo'}))  # last: the pair is complete
        done = k + len(ids)
        print(f'{done}/{len(todo)}  open {(t1 - t) / len(ids):.1f}s  close {(t2 - t1) / len(ids):.1f}s each  '
              f'left {(time.time() - t0) / done * (len(todo) - done) / 60:.0f} min  vram {torch.cuda.max_memory_reserved() / 1e9:.1f}G', flush=True)


if __name__ == '__main__':
    main()
